from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent.parent.parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from agent.graph.workflow import (  # noqa: E402
    DEFAULT_EVAL_K,
    DEFAULT_EVAL_N_SAMPLES,
    run_evaluation,
    _format_eval_report,
    _write_eval_logs,
)


def main() -> None:
    print(
        "[eval_pipeline] File nay da DEPRECATED — dang goi lai "
        "agent.graph.workflow.run_evaluation(). Khuyen nghi dung truc tiep: "
        "`cd src && python -m agent.graph.workflow` tu lan sau.\n"
    )
    result = run_evaluation(k=DEFAULT_EVAL_K, n_samples=DEFAULT_EVAL_N_SAMPLES, seed=42)
    print(_format_eval_report(result))
    log_path, json_path = _write_eval_logs(result)
    print(f"\nDa ghi log:\n  {log_path}\n  {json_path}")


if __name__ == "__main__":
    main()
