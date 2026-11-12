"""
bench_quantization_vi.py
-------------------------
Bổ sung cho bench_quantization (mục 12 EVALUATION.md): bước ĐỌC CV của Q8_0 và Q4_K_M trên cả 24 CV tiếng Việt của
diverse_cv (6 hồ sơ x 4 bố cục: DOCX / PDF, một cột / sidebar). Lần đo chính chỉ có 6 CV tiếng Việt (DOCX một cột) và Q4
kém Q8 ở 2/6. Cùng prompt, tham số, hậu xử lý và cách chấm như bench_quantization; mỗi CV một lần (temperature 0, đã kiểm
3 lượt cho câu trả lời giống hệt).

CHẠY (từ src/, cần Ollama có cv2job-core và cv2job-core-q8):  python -m agent.Eval.bench_quantization_vi
ĐẦU RA: results/quantization/vi24.{json,md}
Giới hạn: 6 nội dung hồ sơ khác nhau (mỗi hồ sơ 4 bố cục), CV tổng hợp; không đo tốc độ (xem mục 12).
"""

from __future__ import annotations

import json
import time

import numpy as np

from agent.Eval.bench_quantization import BASE, MODELS, OPTS, OUT, call, cv_fields, cv_score, unload_all
from parsers import cv_parser as cvp
from parsers.Eval.bench_cv_groups import HERE as CV_DIR


def load_vi() -> dict:
    out = {}
    for it in map(json.loads, (CV_DIR / "diverse_cv" / "labels.jsonl").read_text(encoding="utf-8").splitlines()):
        if it["lang"] == "vi":
            text = cvp.get_cv_text(CV_DIR / "diverse_cv" / it["file"])["text"]
            out[it["file"]] = {**it, "text": text, "prompt": cvp._PROMPT.format(
                notice=cvp.UNTRUSTED_NOTICE, cv=cvp.wrap_untrusted(text[:cvp.MAX_CV_CHARS_FOR_LLM]))}
    return out


def main():
    cvs = load_vi()
    assert len(cvs) == 24, len(cvs)
    res = {}
    for label, model in MODELS:
        unload_all()
        call(model, "Reply with {}.", OPTS["cv"])
        rows = []
        for k, c in cvs.items():
            t = time.perf_counter()
            raw = call(model, c["prompt"], OPTS["cv"]).get("response", "")
            f = cv_fields(raw, c["text"])
            rows.append({"file": k, "layout": c["layout"], "occupation": c["occupation"], "s": round(time.perf_counter() - t, 1),
                         **cv_score(f, c), "got_title": f.get("title"), "n_skills": len(f.get("skills") or [])})
            print(f"  [{label}] {k} recall {rows[-1]['skill_recall']:.2f} {rows[-1]['s']} s", flush=True)
        res[label] = rows
    unload_all()
    (OUT / "vi24.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

    def agg(rows):
        return (f"{sum(r['name'] for r in rows)}/{len(rows)} | {sum(r['title'] for r in rows)}/{len(rows)} | "
                f"{sum(r['years'] for r in rows)}/{len(rows)} | {np.mean([r['skill_recall'] for r in rows]):.3f}")

    L = ["# Đọc CV tiếng Việt: Q8_0 so với Q4_K_M trên 24 CV", "",
         "24 CV tiếng Việt của `diverse_cv` (6 hồ sơ x 4 bố cục), cùng prompt và cách chấm như `bench_quantization`.", "",
         "| Bản | Tên đúng | Chức danh đúng | Số năm đúng | Recall kỹ năng |", "|---|---|---|---|---|"]
    L += [f"| {lab} | {agg(rows)} |" for lab, rows in res.items()]
    L += ["", "Theo bố cục (recall kỹ năng):", "", "| Bố cục | " + " | ".join(res) + " |", "|---|" + "---|" * len(res)]
    for lay in sorted({r["layout"] for r in next(iter(res.values()))}):
        L.append(f"| {lay} | " + " | ".join(f"{np.mean([r['skill_recall'] for r in rows if r['layout'] == lay]):.3f}" for rows in res.values()) + " |")
    a, b = res.values()
    diff = [(x["file"], x["skill_recall"], y["skill_recall"], x["title"], y["title"]) for x, y in zip(a, b)
            if x["skill_recall"] != y["skill_recall"] or x["title"] != y["title"]]
    L += ["", f"CV hai bản cho kết quả khác nhau: {len(diff)}/24", "", "| File | Recall Q8 | Recall Q4 | Chức danh Q8 | Chức danh Q4 |",
          "|---|---|---|---|---|"] + [f"| {f} | {r8:.2f} | {r4:.2f} | {'đúng' if t8 else 'sai'} | {'đúng' if t4 else 'sai'} |"
                                     for f, r8, r4, t8, t4 in diff]
    (OUT / "vi24.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    print(BASE)
    main()
