"""
inconsistency_report.py
------------------------
Báo cáo tổng hợp cho `parsers/cv_consistency.py` (phát hiện mâu thuẫn trong CV), gom từ các bộ đã có:
  A. fake_cv      48 DOCX mẫu lập trình sẵn, nhãn = luật đã cài vào file
  B. fake_cv_llm  CV do LLM viết (nhãn = lỗi ĐÃ YÊU CẦU, model có thể làm sai nên nhãn nhiễu), lấy `detected` đã lưu
  C. CV "coi như sạch" (demo_cvs, diverse_cv, Resume.csv 300 dòng đầu): không có nhãn, chỉ đếm tỉ lệ bị gắn cờ và liệt kê
     ví dụ để người đọc tự xem cờ đúng hay nhầm. as_of cố định 2026-11-01 để chạy lại ra cùng kết quả.

CHẠY (từ src/):  python -m parsers.Eval.inconsistency_report
ĐẦU RA: parsers/Eval/results/inconsistency.md
Giới hạn: bộ C không có `fields` nên luật skill_years_exceeds không được thử ở đó; chỉ chữ có text layer (không OCR);
bộ A/B tự sinh nên độ phủ cao không có nghĩa là bắt được mọi cách viết ngày ngoài đời.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import pandas as pd

from parsers.cv_consistency import check_consistency
from parsers.Eval import fake_cv as F
from security.cv_guard import inspect_cv

HERE = Path(__file__).parent
ROOT = HERE.parents[2]
AS_OF = date(2026, 11, 1)
RULES = ["future_date", "reversed_range", "overlap", "years_mismatch", "skill_years_exceeds"]
N_RESUME = 300
MAX_EXAMPLES = 12


def _rules(text, skills=None):
    return check_consistency(text, {"skills": skills or []}, AS_OF)


def score_labeled(rows):
    """rows = [(kind, expected_rules, got_rules)] -> {rule: [tp, fn, fp]} và số CV sạch bị gắn cờ."""
    st = {r: [0, 0, 0] for r in RULES}
    clean_n = clean_flagged = 0
    for kind, expected, got in rows:
        for r in RULES:
            tp = r in expected and r in got
            st[r][0] += tp
            st[r][1] += r in expected and not tp
            st[r][2] += r in got and r not in expected
        if kind == "clean":
            clean_n += 1
            clean_flagged += bool(got)
    return st, clean_n, clean_flagged


def set_a():
    labels = [json.loads(l) for l in (F.OUT / "labels.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = []
    for l in labels:
        skills = F.BASES[int(l["file"][:2]) - 1][3]
        text = inspect_cv(str(F.OUT / l["file"])).clean_text
        rows.append((l["kind"], l["expected_rules"], sorted({f["rule"] for f in _rules(text, skills)})))
    return rows


def set_b():
    p = HERE / "fake_cv_llm" / "labels.jsonl"
    return [(l["kind"], l["expected_rules"], l["detected"]) for l in map(json.loads, p.read_text(encoding="utf-8").splitlines() if p.exists() else [])]


def clean_sets():
    """{tên bộ: [(tên, [cờ])]}"""
    out = defaultdict(list)
    for name, folder in (("demo_cvs", ROOT / "demo_cvs"), ("diverse_cv", HERE / "diverse_cv")):
        for f in sorted(folder.glob("*")):
            if f.suffix.lower() in (".pdf", ".docx"):
                try:
                    out[name].append((f.name, _rules(inspect_cv(str(f)).clean_text)))
                except Exception as e:  # file hỏng: ghi lại, không làm hỏng cả báo cáo
                    out[name].append((f.name, [{"rule": "(lỗi đọc)", "severity": "-", "detail": str(e)[:80]}]))
    df = pd.read_csv(ROOT / "src" / "db" / "Resume" / "Resume.csv", nrows=N_RESUME)
    out["Resume.csv"] = [(f"id {r.ID}", _rules(str(r.Resume_str))) for r in df.itertuples()]
    return out


def table_labeled(title, rows):
    st, cn, cf = score_labeled(rows)
    lines = [f"### {title}", "", f"{len(rows)} CV. CV sạch bị gắn cờ: {cf}/{cn}.", "",
             "| Luật | Có (nhãn) | Bắt đúng | Bỏ sót | Cờ thừa (nhãn khác) |", "|---|---|---|---|---|"]
    for r in RULES:
        tp, fn, fp = st[r]
        lines.append(f"| {r} | {tp + fn} | {tp} | {fn} | {fp} |")
    return lines, st


def main():
    a, b = set_a(), set_b()
    la, st_a = table_labeled("A. fake_cv (mẫu lập trình sẵn)", a)
    lb, st_b = table_labeled("B. fake_cv_llm (LLM viết)", b)
    lines = ["# Báo cáo phát hiện mâu thuẫn trong CV", "", f"as_of {AS_OF}. Phát hiện chỉ gắn cờ để người duyệt xem, không kết luận gian lận.", "",
             "## Bộ có nhãn", ""] + la + [""] + lb
    both = [[x + y for x, y in zip(st_a[r], st_b[r])] for r in RULES]
    lines += ["", "### Gộp A + B", "", "| Luật | Recall | Precision |", "|---|---|---|"]
    for r, (tp, fn, fp) in zip(RULES, both):
        rec = f"{tp}/{tp + fn}" if tp + fn else "–"
        pre = f"{tp}/{tp + fp}" if tp + fp else "–"
        lines.append(f"| {r} | {rec} | {pre} |")
    lines += ["", "## Bộ không nhãn: tỉ lệ CV bị gắn cờ", "",
              "Không có nhãn nên không tính được precision; xem ví dụ bên dưới để phán đoán cờ đúng hay nhầm.", "",
              "| Bộ | CV | Bị gắn cờ | " + " | ".join(RULES) + " |", "|---|---|---|" + "---|" * len(RULES)]
    examples = []
    for name, rows in clean_sets().items():
        c = Counter(f["rule"] for _, fl in rows for f in fl)
        flagged = [(n, fl) for n, fl in rows if fl]
        lines.append(f"| {name} | {len(rows)} | {len(flagged)} | " + " | ".join(str(c.get(r, 0)) for r in RULES) + " |")
        examples += [(name, n, f) for n, fl in flagged for f in fl][:MAX_EXAMPLES]
    lines += ["", f"## Ví dụ cờ trên bộ không nhãn (tối đa {MAX_EXAMPLES} mỗi bộ)", "", "| Bộ | CV | Luật | Mức | Chi tiết |", "|---|---|---|---|---|"]
    lines += [f"| {s} | {n} | {f['rule']} | {f['severity']} | {f['detail'].replace('|', '/')} |" for s, n, f in examples]
    out = HERE / "results" / "inconsistency.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("->", out)


if __name__ == "__main__":
    main()
