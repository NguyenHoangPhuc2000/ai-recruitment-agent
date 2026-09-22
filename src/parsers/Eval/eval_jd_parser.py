"""
eval_jd_parser.py
-------------------
>>> SCRIPT NAY CHI DUNG DE DEBUG RIENG BASELINE #1 <<<
So lieu dua vao slide 6 cua deck PHAI lay tu
agent/Eval/eval_pipeline.py (eval end-to-end ca 2 baseline noi tiep
nhau dung nhu pipeline that) — script o day chi danh gia skill
extraction don le tren JD tu viet, KHONG di qua Candidate Retrieval
nen khong cho biet loi parse anh huong the nao den ket qua cuoi. Chi
chay file nay khi can co lap loi rieng cho JD Parser.

Do Precision@K, Recall@K, MRR, nDCG@K, Hit Rate@K cho baseline
"JD Parser (Local LLM)" — slide 6 cua deck Capstone Review 1 — dung
parse_jd() that (goi Ollama/qwen2.5 that, khong mock).

VE GOLD LABELS:
    Chua co tap nhan CV-JD/JD-skill lon o muc do dataset (VietJobs/
    resume-job-description-fit chi co nhan fit-score, khong co nhan
    skill-level). Script nay dung mot GOLD SET NHO, gan tay
    (gold_jd_set.json, 10 JD, tieng Anh + tieng Viet) de co con so
    THAT thay vi bo trong slide — phai neu ro day la smoke-test set,
    se duoc thay bang tap nhan lon hon (VietJobs) o Phase 1/2.

CACH AP DUNG 5 METRIC CHO BAI TOAN EXTRACTION (khong phai ranking
thuan tuy nhu retrieval):
    - "ranked_ids" = list required_skills ma parse_jd() tra ve, GIU
      NGUYEN THU TU tra ve tu LLM/fallback (coi nhu 1 "ranking" nhi
      phan dung/sai so voi gold_skills).
    - "relevant_ids" = gold_skills (chuan hoa lowercase de so sanh
      khong phan biet hoa/thuong, vi LLM co the tra ve "python" thay
      vi "Python").
    - K = so skill toi da xet (mac dinh = so luong gold_skills cua
      tung JD, tuc "Precision/Recall @ so skill ky vong").
    Rieng min_experience/education KHONG phai ranking — duoc bao cao
    THEM (khong nam trong 5 metric slide 9) duoi dang exact-match
    accuracy, de khong mat thong tin huu ich cho baseline review.

Cach chay (can Ollama dang chay + da pull model qwen2.5, xem
LOCAL_LLM_MODEL trong jd_parser.py):
    cd src/parsers
    python Eval/eval_jd_parser.py

Output:
    - In bang ket qua trung binh ra console.
    - Ghi log vao:
        <repo_root>/logs/eval_jd_parser_<timestamp>.log
        <repo_root>/logs/eval_jd_parser_<timestamp>.json
        <repo_root>/logs/eval_jd_parser_latest.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# eval_jd_parser.py nam o src/parsers/Eval/, con jd_parser.py nam o
# src/parsers/ (thu muc cha) — them thu muc cha vao sys.path de import
# phang, giong pattern cua search_test.py ben embeddings.
_PARSERS_DIR = Path(__file__).resolve().parent.parent
if str(_PARSERS_DIR) not in sys.path:
    sys.path.insert(0, str(_PARSERS_DIR))

# metrics.py hien dang o src/embeddings/ — them luon thu muc do vao
# sys.path de tai su dung, tranh copy-paste code tinh metric.
_EMBEDDINGS_DIR = _PARSERS_DIR.parent / "embeddings"
if str(_EMBEDDINGS_DIR) not in sys.path:
    sys.path.insert(0, str(_EMBEDDINGS_DIR))

from jd_parser import parse_jd  # noqa: E402
from metrics import average_metrics, evaluate_single_query  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
_LOG_DIR = _REPO_ROOT / "logs"
_GOLD_SET_PATH = Path(__file__).resolve().parent / "gold_jd_set.json"


def _load_gold_set() -> list[dict]:
    return json.loads(_GOLD_SET_PATH.read_text(encoding="utf-8"))


def run_eval() -> dict:
    gold_set = _load_gold_set()
    if not gold_set:
        raise RuntimeError(f"Gold set rong: {_GOLD_SET_PATH}")

    per_item_log = []
    field_hits = {"min_experience": 0, "education": 0}
    start = time.perf_counter()

    for item in gold_set:
        predicted = parse_jd(item["text"])

        predicted_skills_norm = [s.strip().lower() for s in predicted.get("required_skills", [])]
        gold_skills_norm = {s.strip().lower() for s in item["gold_skills"]}
        k = max(1, len(gold_skills_norm))

        metrics_for_item = evaluate_single_query(predicted_skills_norm, gold_skills_norm, k)

        exp_match = predicted.get("min_experience") == item["gold_min_experience"]
        edu_match = (
            str(predicted.get("education", "")).strip().lower()
            == str(item["gold_education"]).strip().lower()
        )
        field_hits["min_experience"] += int(exp_match)
        field_hits["education"] += int(edu_match)

        per_item_log.append(
            {
                "id": item["id"],
                "jd_text": item["text"],
                "gold_skills": item["gold_skills"],
                "predicted_skills": predicted.get("required_skills", []),
                "gold_min_experience": item["gold_min_experience"],
                "predicted_min_experience": predicted.get("min_experience"),
                "min_experience_match": exp_match,
                "gold_education": item["gold_education"],
                "predicted_education": predicted.get("education"),
                "education_match": edu_match,
                **metrics_for_item,
            }
        )

    elapsed = time.perf_counter() - start
    averaged = average_metrics(
        [
            {kk: vv for kk, vv in row.items() if kk in (
                "precision_at_k", "recall_at_k", "mrr", "ndcg_at_k", "hit_rate_at_k"
            )}
            for row in per_item_log
        ]
    )
    n = len(gold_set)

    return {
        "baseline": "JD Parser (Local LLM) — parse_jd()",
        "method_note": (
            "Skill extraction danh gia bang 5 metric slide 9, coi list "
            "required_skills tra ve nhu 1 ranking nhi phan so voi gold "
            "skills (K = so gold skill cua tung JD). min_experience/"
            "education la exact-match accuracy, bao cao THEM (khong nam "
            "trong 5 metric chinh). Gold set la smoke-test 10 JD viet "
            "tay, chua phai tap nhan lon (VietJobs)."
        ),
        "n_samples": n,
        "elapsed_seconds": round(elapsed, 2),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "averaged_metrics": averaged,
        "field_accuracy": {
            "min_experience_accuracy": field_hits["min_experience"] / n,
            "education_accuracy": field_hits["education"] / n,
        },
        "per_item": per_item_log,
    }


def _format_report(result: dict) -> str:
    m = result["averaged_metrics"]
    fa = result["field_accuracy"]
    lines = [
        "=" * 64,
        "EVAL — JD Parser (Local LLM) baseline",
        "=" * 64,
        f"Timestamp (UTC): {result['timestamp_utc']}",
        f"N JD = {result['n_samples']} | Thoi gian chay = {result['elapsed_seconds']}s",
        f"Method note: {result['method_note']}",
        "-" * 64,
        f"Precision@K (skills) : {m['precision_at_k']:.4f}",
        f"Recall@K (skills)    : {m['recall_at_k']:.4f}",
        f"MRR (skills)         : {m['mrr']:.4f}",
        f"nDCG@K (skills)      : {m['ndcg_at_k']:.4f}",
        f"Hit Rate@K (skills)  : {m['hit_rate_at_k']:.4f}",
        "-" * 64,
        f"[Bo sung] min_experience accuracy : {fa['min_experience_accuracy']:.4f}",
        f"[Bo sung] education accuracy       : {fa['education_accuracy']:.4f}",
        "=" * 64,
    ]
    return "\n".join(lines)


def _write_logs(result: dict) -> tuple[Path, Path]:
    _LOG_DIR.mkdir(parents=True, exist_ok=True)
    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    json_path = _LOG_DIR / f"eval_jd_parser_{ts_tag}.json"
    log_path = _LOG_DIR / f"eval_jd_parser_{ts_tag}.log"
    latest_json_path = _LOG_DIR / "eval_jd_parser_latest.json"

    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    latest_json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    log_path.write_text(_format_report(result) + "\n", encoding="utf-8")

    return log_path, json_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Eval baseline JD Parser (Local LLM)")
    parser.parse_args()

    result = run_eval()
    print(_format_report(result))

    log_path, json_path = _write_logs(result)
    print(f"\nDa ghi log:\n  {log_path}\n  {json_path}")


if __name__ == "__main__":
    main()
