"""
bench_cv_groups.py
-------------------
#16 Benchmark theo NHÓM CV: chạy đúng bước đọc CV của agent (parse_cv: đọc file / OCR -> LLM lõi trích trường ->
validate_cv_fields -> check_consistency) trên ba bộ có nhãn rồi chia kết quả theo nhóm:
  diverse_cv (48): ngôn ngữ VI / EN x DOCX / PDF x 1 cột / sidebar 2 cột
  complex_cv (54): ảnh PNG, ảnh scan JPG, PDF 3 cột, DOCX timeline, thiếu mục, CV tối giản
  fake_cv    (48): CV mâu thuẫn / thao túng (phát hiện cờ SAU khi LLM đọc, khác report.md của bộ đó dùng kỹ năng nguồn)
Các report.md sẵn có của từng bộ chỉ đo "chữ đọc được có chứa nhãn không" (không gọi LLM); file này đo trường LLM trả.

Chấm: tên (đúng hẳn / đúng khi bỏ dấu), chức danh (chứa nhau), số năm (lệch <= 1), kỹ năng (recall: kỹ năng nhãn có
trong danh sách LLM trả, không phân biệt hoa thường, chứa nhau). Nhãn do code sinh bộ dữ liệu ghi, CV là tổng hợp.

CHẠY (từ src/, cần Ollama có cv2job-core):  python -m parsers.Eval.bench_cv_groups            (chạy tiếp phần chưa xong)
                                            python -m parsers.Eval.bench_cv_groups --report   (chỉ dựng lại báo cáo)
ĐẦU RA: results/cv_groups/{rows.jsonl, cv_groups.md}
"""

from __future__ import annotations

import argparse
import json
import time
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "cv_groups"


def _norm(s) -> str:
    return " ".join(str(s or "").casefold().split())


def _plain(s) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", _norm(s).replace("đ", "d")) if unicodedata.category(c) != "Mn")


def load_items() -> list:
    read = lambda d: [json.loads(x) for x in (HERE / d / "labels.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]  # noqa: E731
    div = read("diverse_cv")
    prof = {r["file"][:2]: r for r in div}  # complex_cv dùng lại 6 hồ sơ đầu của diverse_cv (cùng số thứ tự)
    items = [{**r, "set": "diverse_cv", "kind": r["layout"]} for r in div]
    for r in read("complex_cv"):
        p = prof[r["file"][:2]]
        assert p["name"] == r["name"], r["file"]
        items.append({**r, "set": "complex_cv", "title": p["title"], "skills": [] if r["kind"] in ("missing_skills", "minimal") else p["skills"]})
    items += [{**r, "set": "fake_cv"} for r in read("fake_cv")]
    return items


def run_one(it: dict) -> dict:
    from parsers.cv_consistency import check_consistency
    from parsers.cv_parser import parse_cv
    from parsers.cv_schema import validate_cv_fields
    from parsers.cv_validate import CVRejected

    row = {k: it.get(k) for k in ("set", "file", "lang", "kind")}
    t0 = time.perf_counter()
    try:
        res = parse_cv(str(HERE / it["set"] / it["file"]), validate=True)
    except CVRejected as e:
        return {**row, "ok": False, "code": e.code, "seconds": round(time.perf_counter() - t0, 1)}
    except Exception as e:
        return {**row, "ok": False, "code": f"error:{type(e).__name__}", "seconds": round(time.perf_counter() - t0, 1)}
    f, _ = validate_cv_fields(res["fields"])
    flags = check_consistency(res["text"], f, ocr=res["source"] == "ocr")
    got = [_norm(s) for s in f.get("skills") or []]
    want = [_norm(s) for s in it.get("skills") or []]
    row.update(ok=True, source=res["source"], method=res["method"], seconds=round(time.perf_counter() - t0, 1),
               got={k: f.get(k) for k in ("name", "title", "years_experience")}, n_skills=len(got),
               rules=sorted({x["rule"] for x in flags}), guard=sorted({x["type"] for x in res["integrity"].get("findings") or []}))
    if it["set"] != "fake_cv":
        y = f.get("years_experience")
        row.update(name_ok=_norm(f.get("name")) == _norm(it["name"]), name_plain_ok=_plain(f.get("name")) == _plain(it["name"]),
                   title_ok=bool(f.get("title")) and (_norm(it["title"]) in _norm(f["title"]) or _norm(f["title"]) in _norm(it["title"])),
                   years_ok=None if it["kind"] in ("missing_dates", "minimal") else (y is not None and abs(float(y) - it["years"]) <= 1),
                   skill_recall=round(sum(any(w in g or g in w for g in got) for w in want) / len(want), 3) if want else None)
    else:
        row.update(detected=set(it["expected_rules"]) <= set(row["rules"]) and set(it["expected_guard"]) <= set(row["guard"]),
                   extra_rules=sorted(set(row["rules"]) - set(it["expected_rules"])))
    return row


FORMAT = {"docx_single": "DOCX", "docx_sidebar": "DOCX", "docx_timeline": "DOCX", "pdf_single": "PDF chữ", "pdf_sidebar": "PDF chữ",
          "pdf_single_baseline": "PDF chữ", "pdf_3col": "PDF chữ", "image_png": "Ảnh PNG (OCR)", "image_scan_jpg": "Ảnh scan JPG (OCR)"}
LAYOUT = {"docx_single": "1 cột", "pdf_single": "1 cột", "pdf_single_baseline": "1 cột", "docx_sidebar": "2 cột (sidebar)",
          "pdf_sidebar": "2 cột (sidebar)", "pdf_3col": "3 cột", "docx_timeline": "timeline"}


def _table(title: str, groups: dict) -> list:
    frac = lambda rs, k: (lambda xs: f"{sum(xs)}/{len(xs)}" if xs else "-")([r[k] for r in rs if r.get("ok") and r.get(k) is not None])  # noqa: E731
    L = ["", f"## {title}", "", "| Nhóm | n | Đọc được | Tên | Tên (bỏ dấu) | Chức danh | Số năm | Kỹ năng (recall) | LLM lỗi → luật | s/CV |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for g, rs in groups.items():
        ok = [r for r in rs if r.get("ok")]
        rec = [r["skill_recall"] for r in ok if r.get("skill_recall") is not None]
        L.append(f"| {g} | {len(rs)} | {len(ok)}/{len(rs)} | {frac(rs, 'name_ok')} | {frac(rs, 'name_plain_ok')} | {frac(rs, 'title_ok')} | "
                 f"{frac(rs, 'years_ok')} | {sum(rec) / len(rec):.2f}" + f" | {sum(r['method'] == 'fallback' for r in ok)} | "
                 f"{sum(r['seconds'] for r in rs) / len(rs):.0f} |" if rec else
                 f"| {g} | {len(rs)} | {len(ok)}/{len(rs)} | {frac(rs, 'name_ok')} | {frac(rs, 'name_plain_ok')} | {frac(rs, 'title_ok')} | "
                 f"{frac(rs, 'years_ok')} | - | {sum(r['method'] == 'fallback' for r in ok)} | {sum(r['seconds'] for r in rs) / len(rs):.0f} |")
    return L


def report(rows: list, n_total: int) -> str:
    def by(rs, key):
        out: dict = {}
        for r in rs:
            if (k := key(r)) is not None:
                out.setdefault(k, []).append(r)
        return out

    real = [r for r in rows if r["set"] != "fake_cv"]
    div, cx, fake = ([r for r in rows if r["set"] == s] for s in ("diverse_cv", "complex_cv", "fake_cv"))
    L = ["# Benchmark theo nhóm CV (#16)", "",
         f"{len(rows)}/{n_total} file đã chạy qua bước đọc CV thật của agent (đọc file / OCR -> LLM lõi -> schema -> kiểm mâu thuẫn). "
         "CV tổng hợp, nhãn do code sinh dữ liệu ghi. Số năm đúng = lệch <= 1; kỹ năng = recall so với kỹ năng nguồn."]
    L += _table("Theo ngôn ngữ (diverse_cv + complex_cv)", by(real, lambda r: {"en": "Tiếng Anh", "vi": "Tiếng Việt"}[r["lang"]]))
    L += _table("Theo định dạng file", by(real, lambda r: FORMAT.get(r["kind"])))
    L += _table("Theo bố cục (file có lớp chữ)", by(real, lambda r: LAYOUT.get(r["kind"])))
    L += _table("Ngôn ngữ x bố cục (diverse_cv)", by(div, lambda r: f"{r['lang']} · {r['kind']}"))
    L += _table("CV phức tạp theo biến thể (complex_cv)", by(cx, lambda r: r["kind"]))
    rej = [r for r in real if not r.get("ok")]
    L += ["", "## File hợp lệ bị từ chối", ""] + ([f"- {r['file']}: {r['code']}" for r in rej] or ["(không)"])
    L += ["", "## CV giả / mâu thuẫn (fake_cv): phát hiện sau khi LLM đọc", "", "| Loại | n | Phát hiện đúng | Có cờ thừa | Ngôn ngữ en / vi |", "|---|---|---|---|---|"]
    for k, rs in by(fake, lambda r: r["kind"]).items():
        hit = lambda xs: f"{sum(bool(r.get('detected')) for r in xs)}/{len(xs)}"  # noqa: E731
        L.append(f"| {k} | {len(rs)} | {hit(rs)} | {sum(bool(r.get('extra_rules')) for r in rs)} | "
                 f"{hit([r for r in rs if r['lang'] == 'en'])} / {hit([r for r in rs if r['lang'] == 'vi'])} |")
    neg = HERE / "negative_cv" / "labels.jsonl"
    if neg.exists():
        ns = [json.loads(x) for x in neg.read_text(encoding="utf-8").splitlines() if x.strip()]
        L += ["", "## File sai / không phải CV (negative_cv, không chạy lại: số của negative_cv/report.md)", "",
              f"Từ chối đúng mã {sum(r['got'] in r['expected'] for r in ns)}/{len(ns)}."]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    path, items = OUT / "rows.jsonl", load_items()
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    done = {(r["set"], r["file"]) for r in rows}
    todo = [] if a.report else [it for it in items if (it["set"], it["file"]) not in done]
    for i, it in enumerate(todo[:a.limit or None], 1):
        row = run_one(it)
        rows.append(row)
        with path.open("a", encoding="utf-8") as f:  # ghi từng dòng: chạy dở vẫn giữ, chạy lại làm tiếp
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"[{i}/{len(todo)}] {it['set']}/{it['file']} ok={row.get('ok')} {row.get('seconds')}s", flush=True)
    (OUT / "cv_groups.md").write_text(report(rows, len(items)), encoding="utf-8")
    print(f"{len(rows)}/{len(items)} -> {OUT / 'cv_groups.md'}")


if __name__ == "__main__":
    main()
