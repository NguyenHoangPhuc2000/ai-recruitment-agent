"""
eval_pipeline.py — DEPRECATED, giữ lại chỉ để không vỡ import cũ.
--------------------------------------------------------------------
Eval 2 baseline (JD Parser + Candidate Retrieval) giờ đã nằm THẲNG
trong agent/workflow.py và chạy mặc định khi gọi đúng entry point
production:

    cd src
    python -m agent.workflow
    python -m agent.workflow --k 5 --n-samples 30

(dùng --demo nếu chỉ muốn chạy 1 lần demo đơn giản như code cũ, không
eval). Không cần gọi file này nữa — toàn bộ logic (sample job that,
app.invoke(), tinh metric, ghi log vao <repo_root>/logs/) da chuyen
vao workflow.py::run_evaluation() de dam bao chi co MOT noi dinh nghia
"eval nghia la gi" (goi dung app.invoke() that), tranh 2 ban logic
lech nhau theo thoi gian.

File nay chi con la wrapper mong, goi lai ham that trong workflow.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent.parent.parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from agent.workflow import (  # noqa: E402
    DEFAULT_EVAL_K,
    DEFAULT_EVAL_N_SAMPLES,
    run_evaluation,
    _format_eval_report,
    _write_eval_logs,
)


def main() -> None:
    print(
        "[eval_pipeline] File nay da DEPRECATED — dang goi lai "
        "agent.workflow.run_evaluation(). Khuyen nghi dung truc tiep: "
        "`cd src && python -m agent.workflow` tu lan sau.\n"
    )
    result = run_evaluation(k=DEFAULT_EVAL_K, n_samples=DEFAULT_EVAL_N_SAMPLES, seed=42)
    print(_format_eval_report(result))
    log_path, json_path = _write_eval_logs(result)
    print(f"\nDa ghi log:\n  {log_path}\n  {json_path}")


if __name__ == "__main__":
    main()
