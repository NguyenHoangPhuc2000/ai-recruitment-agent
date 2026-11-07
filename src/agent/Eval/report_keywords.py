"""
report_keywords.py
-------------------
Báo cáo phân tích keyword (kỹ năng) trích từ JD và CV, không gọi LLM: đọc kết quả có sẵn.
  - JD: 200 job đã trích (results/labeling_cv2job/rerank/skills_cv2job-core_v2.jsonl)
  - CV: 24 CV đã parse (cv2job_cvs.jsonl, trường parsed.skills)
  - Coverage: tỉ lệ kỹ năng JD xuất hiện trong CV, trên các cặp đã gán nhãn fit 0/1/2 (fit_labels.csv;
    cột 'jd_id' trong file này thực ra là id CV, 'cv_id' là id job — tên cột bị đặt ngược)
Phân loại bằng LUẬT (không phải model): education | certification | soft_skill | tool_tech | domain_skill.
Khớp: strict = cụm từ nằm trọn trong text CV (ranh giới từ); relaxed = >= 50% từ có nghĩa của kỹ năng có trong CV.

CHẠY (từ gốc repo):  python src/agent/Eval/report_keywords.py
ĐẦU RA: src/agent/Eval/results/keywords/{keywords.md, keywords.json}
"""

from __future__ import annotations

import csv
import json
import re
import statistics as st
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
R = HERE / "results"
OUT = R / "keywords"

_EDU = re.compile(r"\b(degree|bachelor|master|ph\.?d|diploma|associate|high school|ged|education|bằng|cử nhân|thạc sĩ)\b", re.I)
_CERT = re.compile(r"\b(certif\w*|licen[sc]\w*|bls|acls|pals|cpr|pmp|cpa|rn|lpn|cdl|clearance|chứng chỉ)\b", re.I)
_SOFT = re.compile(r"\b(communicat\w*|teamwork|team player|leadership|collaborat\w*|problem[- ]solving|time management|"
                   r"adaptab\w*|flexib\w*|creativ\w*|attention to detail|interpersonal|organi[sz]ation\w*|work ethic|"
                   r"customer service|critical thinking|multitask\w*|initiative|reliab\w*|analytical|giao tiếp|làm việc nhóm)\b", re.I)
_TOOL = re.compile(r"\b(excel|word|powerpoint|office|sap|sql|python|java\w*|oracle|tableau|power bi|salesforce|aws|azure|"
                   r"docker|git|linux|autocad|quickbooks|photoshop|figma|jira|react|node\.?js|c\+\+|\.net|erp|crm|hris|epic|"
                   r"software|system|platform|tool)s?\b|\b[A-Z]{2,}[0-9]*\b")
STOP = {"and", "or", "of", "the", "in", "for", "with", "to", "a", "an", "on", "skills", "skill", "experience", "knowledge",
        "ability", "strong", "good", "basic"}
CATS = ["education", "certification", "soft_skill", "tool_tech", "domain_skill"]


def classify(skill: str) -> str:
    if _CERT.search(skill):
        return "certification"
    if _EDU.search(skill):
        return "education"
    if _SOFT.search(skill):
        return "soft_skill"
    if _TOOL.search(skill):
        return "tool_tech"
    return "domain_skill"


def tokens(s: str) -> list:
    return [t for t in re.findall(r"[\w+#.]+", s.lower()) if t not in STOP and len(t) > 1]


def matches(skill: str, text_l: str, tok_set: set) -> tuple:
    """(strict, relaxed)"""
    s = skill.lower().strip()
    strict = bool(s) and re.search(rf"(?<!\w){re.escape(s)}(?!\w)", text_l) is not None
    t = tokens(skill)
    relaxed = strict or (bool(t) and sum(x in tok_set for x in t) / len(t) >= 0.5)
    return strict, relaxed


def stats(xs: list) -> dict:
    return {"n": len(xs), "mean": round(st.mean(xs), 2), "median": st.median(xs), "min": min(xs), "max": max(xs)}


def mix(skills: list) -> dict:
    c = Counter(classify(s) for s in skills)
    n = sum(c.values()) or 1
    return {k: round(100 * c[k] / n, 1) for k in CATS}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = {j["job_id"]: j["skills"] for j in map(json.loads, (R / "labeling_cv2job/rerank/skills_cv2job-core_v2.jsonl").open(encoding="utf-8"))}
    cvs = {c["cv_id"]: c for c in map(json.loads, (HERE / "cv2job_cvs.jsonl").open(encoding="utf-8"))}

    jd_counts = [len(v) for v in jobs.values()]
    cv_counts = [len(c["parsed"].get("skills") or []) for c in cvs.values()]
    all_jd = [s for v in jobs.values() for s in v]
    all_cv = [s for c in cvs.values() for s in (c["parsed"].get("skills") or [])]
    top_jd = Counter(s.lower() for s in all_jd).most_common(10)
    top_cv = Counter(s.lower() for s in all_cv).most_common(10)

    rows = list(csv.DictReader((R / "labeling_cv2job/fit_labels.csv").open(encoding="utf-8")))
    cov = {"0": [], "1": [], "2": []}
    cov_relaxed = {"0": [], "1": [], "2": []}
    for r in rows:
        cv, sk = cvs.get(r["jd_id"]), jobs.get(r["cv_id"])  # tên cột đặt ngược, xem docstring
        if not cv or not sk:
            continue
        text_l = cv["text"].lower()
        tok_set = set(tokens(text_l))
        m = [matches(s, text_l, tok_set) for s in sk]
        cov[r["label"]].append(sum(a for a, _ in m) / len(sk))
        cov_relaxed[r["label"]].append(sum(b for _, b in m) / len(sk))
    pairs = sum(len(v) for v in cov.values())

    res = {"jd": {"counts": stats(jd_counts), "mix_pct": mix(all_jd), "top": top_jd},
           "cv": {"counts": stats(cv_counts), "mix_pct": mix(all_cv), "top": top_cv},
           "coverage": {k: {"n": len(cov[k]), "strict_mean": round(st.mean(cov[k]), 3) if cov[k] else None,
                            "relaxed_mean": round(st.mean(cov_relaxed[k]), 3) if cov_relaxed[k] else None} for k in cov},
           "pairs": pairs}
    (OUT / "keywords.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

    def mixrow(name, m):
        return f"| {name} | " + " | ".join(f"{m[k]}%" for k in CATS) + " |"

    md = ["# Phân tích keyword JD và CV", "",
          f"JD: {len(jobs)} job (cv2job-core v2). CV: {len(cvs)} CV parse. Phân loại bằng luật, khớp bằng chuỗi: "
          "xem docstring `report_keywords.py`.", "",
          "## Số keyword mỗi văn bản", "", "| | n | trung bình | trung vị | min | max |", "|---|---|---|---|---|---|"]
    for name, k in (("JD", "jd"), ("CV", "cv")):
        c = res[k]["counts"]
        md.append(f"| {name} | {c['n']} | {c['mean']} | {c['median']} | {c['min']} | {c['max']} |")
    md += ["", "## Phân loại keyword", "", "| | " + " | ".join(CATS) + " |", "|---|" + "---|" * len(CATS),
           mixrow("JD", res["jd"]["mix_pct"]), mixrow("CV", res["cv"]["mix_pct"]), "",
           "## Keyword hay gặp", "",
           "JD: " + ", ".join(f"{s} ({n})" for s, n in top_jd), "", "CV: " + ", ".join(f"{s} ({n})" for s, n in top_cv), "",
           f"## Coverage: tỉ lệ kỹ năng JD có trong CV ({pairs} cặp đã gán nhãn)", "",
           "| nhãn fit | n cặp | strict | relaxed |", "|---|---|---|---|"]
    names = {"0": "0 (không hợp)", "1": "1 (hợp một phần)", "2": "2 (hợp)"}
    for k in ("0", "1", "2"):
        c = res["coverage"][k]
        md.append(f"| {names[k]} | {c['n']} | {c['strict_mean']} | {c['relaxed_mean']} |")
    means = [res["coverage"][k]["relaxed_mean"] for k in ("0", "1", "2") if res["coverage"][k]["n"]]
    md += ["", "Coverage " + ("tăng đều theo nhãn fit" if means == sorted(means) else "KHÔNG tăng đều theo nhãn fit")
           + " (relaxed). Nhãn chỉ có vài cặp mỗi nhóm nên đọc như xu hướng, không như kết luận thống kê."]
    (OUT / "keywords.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md).encode("ascii", "replace").decode())


if __name__ == "__main__":
    main()
