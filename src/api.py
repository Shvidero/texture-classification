# Сервис одной EfficientNet-B0. Использует тот же predict, что и прямая оценка.
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
import os

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
import torch

from src.core import CLASSES, DEVICE, SPLIT, build, resize
from src.evaluate import SIZES, MIRROR, predict


@asynccontextmanager
async def lifespan(app):
    app.state.ready = False
    model, cp = build(Path(os.getenv("WEIGHTS", "weights/texture.pt")))
    if (cp["config"]["val_specs"] != SIZES or cp["config"]["split_sha256"] != SPLIT
            or cp["config"]["mirror"] != MIRROR):
        raise ValueError("Проверьте конфигурацию модели")
    app.state.model, app.state.run, app.state.task_id = model, cp["config"]["run"], cp["task_id"]
    app.state.ready = True
    yield
    app.state.ready = False


app = FastAPI(title="DTD EfficientNet-B0", lifespan=lifespan)


@app.get("/health")
def health():
    if not getattr(app.state, "ready", False):
        raise HTTPException(503, "Модель ещё не загружена")
    return {"ready": True, "run": app.state.run, "task_id": app.state.task_id,
            "classes": len(CLASSES), "device": DEVICE}


@app.post("/predict")
async def classify(file: UploadFile = File(...)):
    health()
    raw = await file.read(12 * 1024 * 1024 + 1)
    if len(raw) > 12 * 1024 * 1024:
        raise HTTPException(413, "Файл больше 12 МиБ")
    try:
        with Image.open(BytesIO(raw), formats=("JPEG", "PNG", "WEBP")) as img:
            if img.width * img.height > 24000000 or max(img.size) > 12 * min(img.size):
                raise HTTPException(413, "Слишком большое или вытянутое изображение")
            rgb = img.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as err:
        raise HTTPException(400, "Загрузите корректное изображение JPEG, PNG или WebP") from err
    tensors = [resize(rgb, s).unsqueeze(0).to(DEVICE).float().div_(255).sub_(0.5).div_(0.5) for s in SIZES]
    probs = predict(app.state.model, tensors).softmax(1)[0].tolist()
    idx = max(range(len(probs)), key=probs.__getitem__)
    return {"class": CLASSES[idx], "probability": probs[idx],
            "probabilities": dict(zip(CLASSES, probs)), "task_id": app.state.task_id}

