"""Минимальный ASGI-тест FastAPI без сетевого порта и без test."""
import asyncio
import json
from pathlib import Path
from src.api import app
from src.core import ROOT, ROWS, save_json


async def request(path, raw=None):
    method = "POST" if raw is not None else "GET"
    body = b""
    headers = []
    if raw is not None:
        body = (b'--sample\r\nContent-Disposition: form-data; name="file"; filename="a.jpg"\r\n'
                b'Content-Type: image/jpeg\r\n\r\n' + raw + b'\r\n--sample--\r\n')
        headers = [(b"content-type", b"multipart/form-data; boundary=sample"),
                   (b"content-length", str(len(body)).encode())]
    scope = dict(type="http", asgi={"version": "3.0"}, http_version="1.1", method=method,
                 scheme="http", path=path, raw_path=path.encode(), query_string=b"",
                 root_path="", headers=headers, client=("127.0.0.1", 1), server=("localhost", 8000))
    events = []
    async def receive():
        return dict(type="http.request", body=body, more_body=False)
    async def send(event):
        events.append(event)
    await app(scope, receive, send)
    return events[0]["status"], json.loads(events[-1]["body"])


async def main():
    before, _ = await request("/health")
    async with app.router.lifespan_context(app):
        code, h = await request("/health")
        src = ROWS["val"][0]["file"]
        status, response = await request("/predict", (ROOT / src).read_bytes())
        invalid, _ = await request("/predict", b"broken")
        assert before == 503 and code == status == 200 and invalid == 400
        assert h["ready"] and h["task_id"] == response["task_id"]
        assert len(response["probabilities"]) == 47 and abs(sum(response["probabilities"].values()) - 1) < 1e-5
        report = dict(health_before_loading=before, health=code, valid=status, invalid=invalid,
                      metadata=h, val_example=src, prediction=response)
        print(h, status, invalid, src, response["class"])
        Path("checks").mkdir(exist_ok=True)
        save_json("checks/api.json", report)


if __name__ == "__main__":
    asyncio.run(main())

