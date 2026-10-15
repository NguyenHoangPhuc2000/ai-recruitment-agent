"""
eval_tracking.py
-----------------
Ghi kết quả eval vào MLflow: mỗi lần chạy 1 script eval = 1 run trong experiment cùng tên script. Metric = mọi số
trong dict kết quả (lồng nhau -> "a/b/c"; danh sách dòng bảng -> theo cột "name"/"system"/"model" nếu có), param =
tham số dòng lệnh, artifact = file kết quả (.md / .json / nhãn), tag = git commit.

Mặc định lưu cục bộ ở gốc repo: mlflow.db (SQLite) + mlruns/ (artifact); đổi bằng MLFLOW_TRACKING_URI.
Xem:  mlflow ui --backend-store-uri sqlite:///mlflow.db     (từ gốc repo) -> http://localhost:5000
Lỗi MLflow (chưa cài, DB khoá...) chỉ in cảnh báo: eval vẫn ghi file kết quả như cũ.

W&B (tuỳ chọn, ghi SONG SONG với MLflow): đặt WANDB_PROJECT (vd cv2job-eval) -> mỗi lần chạy thêm 1 run W&B cùng
metric (summary), param (config), artifact. Chưa có tài khoản: WANDB_MODE=offline (lưu wandb/ ở gốc repo, đẩy sau bằng
`wandb sync wandb/offline-run-*`). Không đặt WANDB_PROJECT -> bỏ qua.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

ROOT = Path(__file__).resolve().parents[1]
_ROW_KEYS = ("name", "system", "model", "config")


def flatten(obj: Any, prefix: str = "") -> Dict[str, float]:
    """Số (int/float/bool) ở mọi tầng -> {"a/b": v}. Chuỗi, None bị bỏ."""
    out: Dict[str, float] = {}
    if isinstance(obj, bool):
        return {prefix: float(obj)} if prefix else {}
    if isinstance(obj, (int, float)):
        return {prefix: float(obj)} if prefix and obj == obj else {}  # obj == obj: bỏ NaN
    if isinstance(obj, dict):
        items = obj.items()
    elif isinstance(obj, (list, tuple)):
        items = [(next((str(x[k]) for k in _ROW_KEYS if isinstance(x, dict) and k in x), str(i)), x)
                 for i, x in enumerate(obj)]
    else:
        return out
    for k, v in items:
        key = re.sub(r"[^\w\-. /]", "_", f"{prefix}/{k}" if prefix else str(k))[:250]  # "@", ":" không hợp lệ
        out.update(flatten(v, key))
    return out


def _commit() -> Optional[str]:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                              timeout=10).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _log_wandb(experiment: str, metrics: Dict[str, float], params: Optional[Dict[str, Any]],
               artifacts: Iterable[Path]) -> None:
    if not os.getenv("WANDB_PROJECT"):
        return
    try:
        import wandb

        run = wandb.init(project=os.environ["WANDB_PROJECT"], job_type="eval", group=experiment, name=experiment,
                         dir=str(ROOT), config={**{k: str(v)[:500] for k, v in (params or {}).items()},
                                                "git_commit": _commit() or "?"}, reinit="finish_previous")
        run.summary.update(metrics)
        files = [Path(a) for a in artifacts if Path(a).exists()]
        if files:
            art = wandb.Artifact(re.sub(r"[^\w.-]", "_", experiment), type="eval-result")
            for f in files:
                art.add_file(str(f))
            run.log_artifact(art)
        run.finish()
        print(f"[wandb] {experiment}: {len(metrics)} metric -> run {run.id}", flush=True)
    except Exception as e:
        print(f"[wandb] bỏ qua ({type(e).__name__}: {e})", flush=True)


def log_eval(experiment: str, results: Any, params: Optional[Dict[str, Any]] = None,
             artifacts: Iterable[Path] = ()) -> Optional[str]:
    """1 run MLflow (+ W&B nếu có WANDB_PROJECT) cho 1 lần chạy eval. Trả run_id MLflow (None nếu không ghi được)."""
    artifacts = list(artifacts)
    _log_wandb(experiment, flatten(results), params, artifacts)
    try:
        import mlflow

        mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI") or f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
        if mlflow.get_experiment_by_name(experiment) is None:  # artifact ở gốc repo, không phụ thuộc thư mục đang chạy
            mlflow.create_experiment(experiment, artifact_location=(ROOT / "mlruns" / experiment).as_uri())
        mlflow.set_experiment(experiment)
        with mlflow.start_run() as run:
            mlflow.set_tags({"git_commit": _commit() or "?"})
            if params:
                mlflow.log_params({k: str(v)[:500] for k, v in params.items()})
            metrics = flatten(results)
            if metrics:
                mlflow.log_metrics(metrics)
            for a in artifacts:
                if Path(a).exists():
                    mlflow.log_artifact(str(a))
            print(f"[mlflow] {experiment}: {len(metrics)} metric -> run {run.info.run_id[:8]}", flush=True)
            return run.info.run_id
    except Exception as e:  # theo dõi thí nghiệm là phụ, không làm hỏng eval
        print(f"[mlflow] bỏ qua ({type(e).__name__}: {e})", flush=True)
        return None
