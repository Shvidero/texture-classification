# Однократная итоговая оценка зафиксированных весов с записью в ClearML.

import argparse
import os
from pathlib import Path
from src.evaluate import evaluate
from src.verify import read, sha

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, default=Path("weights/texture.pt"))
    parser.add_argument("--online", action="store_true")
    args = parser.parse_args()
    output = Path("checks") / ("test_" + args.weights.stem)
    if (output / "test.json").exists():
        raise FileExistsError("Оценка уже выполнена. Используйте сохранённый результат.")
    lock = read("checks/protocol.json")
    if sha(args.weights) != lock['sha256']['weights/texture.pt']:
        raise ValueError("Разрешена только модель из протокола")
    for filename,digest in lock['sha256'].items():
        if sha(filename)!=digest:
            raise ValueError("После фиксации изменён файл " + filename)
    if not args.online:
        os.environ["CLEARML_OFFLINE_MODE"] = "1"
        os.environ["CLEARML_CACHE_DIR"] = str(Path("tracker").resolve())
    from clearml import Task
    task = Task.init(project_name="Texture Classification", task_name="DTD B0 - held-out test",
                     task_type=Task.TaskTypes.testing, reuse_last_task_id=False,
                     auto_connect_frameworks=False, output_uri=True)
    try:
        result = evaluate(args.weights, output, split="test")
        task.set_parameter("Model/training_task", result["task_id"])
        task.set_parameter("Model/sha256", result["model_sha256"])
        for name, value in result["metrics"].items():
            task.get_logger().report_scalar(name, "test", value=value, iteration=0)
        for path in output.glob("test*"):
            task.upload_artifact(path.name, str(path), wait_on_upload=True)
        (output / "task_id.txt").write_text(task.id, encoding="utf-8")
    finally:
        task.close()

