"""
eval_cv_extraction.py
----------------------
Chạy và so sánh 2 baseline trích xuất CV từ ảnh (xem baselines.py) trên bộ CV có ground truth
(synth_cvs.py). Metric theo đề bài FA26AI45:
  - JSON Extraction Accuracy : tỉ lệ trường đúng (6 trường đơn: name, email, phone, title, years, education)
  - Exact-all                : tỉ lệ CV đúng cả 6 trường
  - Skill Extraction P/R/F1  : so tập kỹ năng (micro trên toàn bộ CV)
  - ANLS                     : Average Normalized Levenshtein Similarity (metric chuẩn DocVQA) cho trường chuỗi
  - Latency (OCR + model) / CV, bộ nhớ GPU đỉnh
Chuẩn hoá khi chấm (áp dụng như nhau cho mọi baseline):
  name/title: bỏ hoa-thường, dấu câu, khoảng trắng thừa · email: lấy địa chỉ email trong câu trả lời ·
  phone: chỉ so chữ số · education: so cấp bằng (Associate/Bachelor/Master/PhD) ·
  skills: so theo chữ-số liền (OCR hay mất khoảng trắng: "CustomerService" == "Customer Service").

CHẠY (từ src/)
  python -m parsers.cv_ocr.eval_cv_extraction                  # cả 2 baseline, 60 CV
  python -m parsers.cv_ocr.eval_cv_extraction --only donut --limit 10
  python -m parsers.cv_ocr.eval_cv_extraction --only ocr_llm   # B3 = OCR -> Qwen (cv_parser.py)
ĐẦU RA: src/parsers/Eval/results/cv_extraction.{md,json}, cv_extraction_predictions.jsonl
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from parsers.cv_ocr.baselines import DonutOCRFree, LayoutLMv3OCR, load_image
from parsers.cv_parser import OcrLLMExtractor

_SRC = Path(__file__).resolve().parents[2]
DATA_DIR = _SRC / "parsers" / "Eval" / "cv_synth"
OUT_DIR = _SRC / "parsers" / "Eval" / "results"
SCALAR_FIELDS = ["name", "email", "phone", "title", "years_experience", "education"]
ANLS_FIELDS = ["name", "email", "phone", "title"]
BASELINES = {"layoutlmv3": LayoutLMv3OCR, "donut": DonutOCRFree, "ocr_llm": OcrLLMExtractor}


# --------------------------------------------------------------------------
# Chuẩn hoá & chấm điểm
# --------------------------------------------------------------------------
def _norm_text(s: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", (s or "").casefold()).split())


def _norm_email(s: str) -> str:
    m = re.search(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", (s or "").replace(" ", ""))
    return m.group().lower() if m else ""


def _digits(s: str) -> str:
    return re.sub(r"\D", "", s or "")


def degree_level(s: str) -> Optional[str]:
    s = (s or "").casefold()
    for level, pat in (("PhD", r"ph\.?\s?d|doctor"), ("Master", r"master|mba|m\.?sc"),
                       ("Associate", r"associate"), ("Bachelor", r"bachelor|\bb\.?s\.?\b|\bb\.?a\.?\b")):
        if re.search(pat, s):
            return level
    return None


def _skill_key(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (s or "").casefold())


def _anls(pred: str, truth: str, tau: float = 0.5) -> float:
    a, b = _norm_text(pred), _norm_text(truth)
    if not a and not b:
        return 1.0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    nl = prev[-1] / max(len(a), len(b))
    return 1 - nl if nl < tau else 0.0


def score_cv(pred: Dict, truth: Dict) -> Dict:
    ok = {
        "name": _norm_text(pred["name"]) == _norm_text(truth["name"]),
        "email": _norm_email(pred["email"]) == truth["email"].lower(),
        "phone": _digits(pred["phone"]) == _digits(truth["phone"]),
        "title": _norm_text(pred["title"]) == _norm_text(truth["title"]),
        "years_experience": pred["years_experience"] == truth["years_experience"],
        "education": degree_level(pred["education"]) == truth["education_level"],
    }
    p_sk = {_skill_key(s) for s in pred["skills"]} - {""}
    t_sk = {_skill_key(s) for s in truth["skills"]}
    tp = len(p_sk & t_sk)
    row = {f"acc_{k}": float(v) for k, v in ok.items()}
    row.update({f"anls_{k}": _anls(pred[k], truth[k]) for k in ANLS_FIELDS})
    row.update({"json_acc": float(np.mean(list(ok.values()))), "exact_all": float(all(ok.values())),
                "skill_tp": tp, "skill_pred": len(p_sk), "skill_true": len(t_sk)})
    return row


def summarize(df: pd.DataFrame) -> Dict:
    tp, npred, ntrue = df["skill_tp"].sum(), df["skill_pred"].sum(), df["skill_true"].sum()
    p = tp / npred if npred else 0.0
    r = tp / ntrue if ntrue else 0.0
    out = {"n_cv": len(df), "json_acc": df["json_acc"].mean(), "exact_all": df["exact_all"].mean(),
           "skill_p": p, "skill_r": r, "skill_f1": 2 * p * r / (p + r) if p + r else 0.0,
           "anls_mean": df[[f"anls_{k}" for k in ANLS_FIELDS]].to_numpy().mean(),
           "latency_s_mean": df["latency_s"].mean(), "latency_s_p50": df["latency_s"].median(),
           "ocr_s_mean": df["ocr_s"].mean(),
           "fallback_rate": df["fallback"].mean() if "fallback" in df else 0.0}
    out.update({f"acc_{k}": df[f"acc_{k}"].mean() for k in SCALAR_FIELDS})
    return out


# --------------------------------------------------------------------------
# Chạy
# --------------------------------------------------------------------------
def run_baseline(key: str, labels: List[Dict], data_dir: Path = DATA_DIR) -> List[Dict]:
    import torch

    cls = BASELINES[key]
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t_load = time.perf_counter()
    ext = cls()
    load_s = time.perf_counter() - t_load
    rows = []
    for i, truth in enumerate(labels):
        img = load_image(data_dir / truth["image"])
        t0 = time.perf_counter()
        pred = ext.extract(img)
        lat = time.perf_counter() - t0
        rows.append({"baseline": cls.name, "id": truth["id"], "template": truth["template"],
                     "scanned": truth["scanned"], "latency_s": lat, "ocr_s": ext.last_timing.get("ocr_s", 0.0),
                     "fallback": float(ext.last_timing.get("fallback", False)),
                     "pred": pred, **score_cv(pred, truth)})
        print(f"  [{cls.name}] {i + 1}/{len(labels)} {truth['id']} json_acc={rows[-1]['json_acc']:.2f} "
              f"{lat:.1f}s", flush=True)
    gpu_mb = torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else 0.0
    for r in rows:
        r["gpu_peak_mb"], r["load_s"] = gpu_mb, load_s
    del ext
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rows


def write_report(rows: List[Dict], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([{k: v for k, v in r.items() if k != "pred"} for r in rows])
    df["fallback"] = df.get("fallback", pd.Series(0.0, index=df.index)).fillna(0.0)  # B1/B2 không có fallback
    with (out / "cv_extraction_predictions.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:  # lưu đủ metric để lần chạy --only sau gộp lại được
            f.write(json.dumps(r, ensure_ascii=False, default=float) + "\n")

    overall = {b: summarize(g) | {"gpu_peak_mb": g["gpu_peak_mb"].iloc[0], "load_s": g["load_s"].iloc[0]}
               for b, g in df.groupby("baseline")}
    by_cond = {f"{b} | {t} | {'scan' if s else 'clean'}": summarize(g)
               for (b, t, s), g in df.groupby(["baseline", "template", "scanned"])}
    (out / "cv_extraction.json").write_text(json.dumps({"overall": overall, "by_condition": by_cond},
                                                       ensure_ascii=False, indent=2, default=float), encoding="utf-8")

    main_cols = ["json_acc", "exact_all", "skill_p", "skill_r", "skill_f1", "anls_mean",
                 "latency_s_mean", "ocr_s_mean", "gpu_peak_mb", "fallback_rate"]
    field_cols = [f"acc_{k}" for k in SCALAR_FIELDS]
    t_main = pd.DataFrame(overall).T[main_cols].astype(float).round(3)
    t_field = pd.DataFrame(overall).T[field_cols].astype(float).round(3)
    t_cond = pd.DataFrame(by_cond).T[["n_cv", "json_acc", "skill_f1", "anls_mean"]].astype(float).round(3)
    md = ["# Trích xuất CV từ ảnh — so sánh baseline (zero-shot)\n",
          f"Bộ dữ liệu: {df['id'].nunique()} CV ảnh tổng hợp (`synth_cvs.py`), 2 layout, 1/2 giả lập scan. "
          "Không model nào fine-tune trên CV. B3 = OCR -> Qwen (`cv_parser.py`).\n",
          "\n## Tổng quan\n\n" + t_main.to_markdown(),
          "\n\n## Độ chính xác từng trường\n\n" + t_field.to_markdown(),
          "\n\n## Theo layout / chất lượng ảnh\n\n" + t_cond.to_markdown(), "\n"]
    (out / "cv_extraction.md").write_text("\n".join(md), encoding="utf-8")
    print("\n" + t_main.to_string() + "\n\n" + t_field.to_string() + "\n\n" + t_cond.to_string())
    print(f"\nĐã lưu: {out / 'cv_extraction.md'}")


def main():
    ap = argparse.ArgumentParser(description="So sánh 2 baseline trích xuất CV từ ảnh")
    ap.add_argument("--only", choices=list(BASELINES), default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--data-dir", default=str(DATA_DIR))
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    args = ap.parse_args()

    from transformers.utils import logging as hf_logging

    hf_logging.set_verbosity_error()
    labels = [json.loads(l) for l in (Path(args.data_dir) / "labels.jsonl").open(encoding="utf-8")][: args.limit]
    out = Path(args.out_dir)
    prev_path = out / "cv_extraction_predictions.jsonl"
    # Kết quả các baseline từ lần chạy trước (chỉ bản có metric); baseline chạy lại sẽ thay thế.
    prev = [r for r in map(json.loads, prev_path.open(encoding="utf-8")) if "json_acc" in r] if prev_path.exists() else []
    rows: List[Dict] = []
    for key in ([args.only] if args.only else list(BASELINES)):
        print(f"\n>>> {key}")
        rows += run_baseline(key, labels, Path(args.data_dir))
        done = {r["baseline"] for r in rows}
        # Ghi sau MỖI baseline: baseline sau lỗi (vd hết VRAM) không làm mất kết quả baseline trước.
        write_report(rows + [r for r in prev if r["baseline"] not in done], out)


if __name__ == "__main__":
    main()
