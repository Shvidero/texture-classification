# Переносит измерения конкретного запуска из локальной истории в ClearML.
import argparse
import json
import os
from pathlib import Path


def register(folder, online=False, weights=None):
    if not online:
        os.environ["CLEARML_OFFLINE_MODE"] = "1"
        os.environ["CLEARML_CACHE_DIR"] = str(Path("tracker").resolve())
    from clearml import Task
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    history = json.loads((folder / "history.json").read_text(encoding="utf-8"))
    task = Task.init(project_name="Texture Classification", task_name=f"DTD B0 RA4 - {folder.name}",
                     reuse_last_task_id=False, auto_connect_frameworks=False,
                     auto_resource_monitoring=False, output_uri=True)
    try:
        task.set_comment("Linear probe on fixed DTD. Metrics imported from the per-epoch JSON log. Frozen RA4, FP32.")
        task.connect(cfg, name="Training")
        task.set_parameter("Results/local_weights", str(folder / "head.pt"))
        log = task.get_logger()
        for row in history:
            for split in ("train", "val"):
                for key in ("loss", "accuracy", "macro_f1", "correct"):
                    log.report_scalar(key, split, value=row[split][key], iteration=row["epoch"])
        for name in ("config.json", "history.json", "head.pt", "best.json"):
            task.upload_artifact(name, artifact_object=str(folder / name), wait_on_upload=True)
        if weights:
            import torch
            cp = torch.load(weights, weights_only=True, map_location="cpu")
            if "task_id" not in cp and cp["config"]["run"] == folder.name:
                cp["task_id"] = task.id
                torch.save(cp, weights)
            task.upload_artifact("model", artifact_object=str(weights), wait_on_upload=True)
        (folder / "task_id.txt").write_text(task.id, encoding="utf-8")
        return task.id
    finally:
        task.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--online", action="store_true")
    p.add_argument("--weights", type=Path)
    a = p.parse_args()
    register(a.folder, a.online, a.weights)

