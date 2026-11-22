"""
eval_false_missing.py
----------------------
Đo tỉ lệ báo "chưa thấy trong CV" NHẦM của SkillMatcher trên CV tổng hợp có nhãn theo cách xây dựng
(false_missing_cases.json): mỗi CV gồm các cặp (kỹ năng JD, câu CV chứng minh kỹ năng đó) -> nhãn "có", và các kỹ năng
không có trong CV -> nhãn "không có": "absent" = khác nghề (dễ), "absent_near" = CÙNG nghề (khó, giống JD thật). So đúng như phiên / giải thích: match(kỹ năng JD, cv_phrases, toàn văn).

Kiểu diễn đạt (kind): verbatim (nguyên văn, mẫu đối chứng), inflect (cùng từ khác dạng: "Lesson planning" ~ "planned
lessons"), paraphrase (việc cụ thể, không chung từ: "Content creation" ~ "wrote press releases"), abbrev (viết tắt),
tool (công cụ ngầm chứa kỹ năng), vi_verbatim / vi_paraphrase (JD và CV tiếng Việt), crosslang (JD tiếng Anh, CV tiếng Việt).

Giới hạn: các cặp do LLM (Claude) viết, không phải người làm HR; chỉ đo các kiểu diễn đạt đã nghĩ ra; CV ngắn (8 dòng
kinh nghiệm), "kỹ năng đã parse" lấy thẳng từ dòng Skills (không qua LLM đọc CV) nên không đo lỗi của bước đọc CV.

CHẠY (từ src/):  python -m agent.Eval.eval_false_missing            (cần bge-m3 hoặc RETRIEVAL_URL)
                 python -m agent.Eval.eval_false_missing --no-embed  (bỏ bước so nghĩa: chỉ nguyên văn + text_evidence)
                 python -m agent.Eval.eval_false_missing --rich     (hồ sơ đã parse = công cụ + cả 8 kỹ năng CV có:
                                                                     trần trên của bước đọc CV; chỉ để đo báo "đã có" nhầm)
ĐẦU RA: results/false_missing/false_missing[_noembed|_rich].{json,md}
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

import agent.nodes  # noqa: F401  (sys.path cho embeddings/)
from agent.explain import SkillMatcher, cv_phrases

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "false_missing"


def cv_text(c: dict) -> str:
    return "\n".join([c["title"], "Skills: " + ", ".join(c["skills"]), "Experience"] + [it[2] for it in c["items"]]
                     + ["Education", c["education"]])


def run(cases: list, embed: bool = True, rich: bool = False) -> dict:
    m, rows = SkillMatcher(), []
    for c in cases:
        cv = {k: c[k] for k in ("title", "skills", "education")}
        if rich:  # bước đọc CV thật trả cả cụm chung ("accounting"), không chỉ tên công cụ
            cv["skills"] = c["skills"] + [it[1] for it in c["items"]]
        jd = [it[1] for it in c["items"]] + c["absent"] + c.get("absent_near", [])
        ph = cv_phrases(cv)
        emb = None if embed else {s: np.zeros(1, dtype=np.float32) for s in jd + ph}  # cosine 0: không bao giờ khớp nghĩa
        res = m.match(jd, ph, cv_text(c), emb)
        how = {s: ("nguyên văn" if ev.startswith("nguyên văn") else "so nghĩa" if ev.startswith("≈") else "text_evidence", ev)
               for s, ev in res["matched"]}
        for kind, skill, line in c["items"]:
            rows.append({"cv": c["id"], "lang": c["lang"], "kind": kind, "skill": skill, "line": line, "truth": True,
                         "found": skill in how, "how": how.get(skill, ("", ""))[0], "evidence": how.get(skill, ("", ""))[1]})
        for kind in ("absent", "absent_near"):
            for skill in c.get(kind, []):
                rows.append({"cv": c["id"], "lang": c["lang"], "kind": kind, "skill": skill, "line": "", "truth": False,
                             "found": skill in how, "how": how.get(skill, ("", ""))[0], "evidence": how.get(skill, ("", ""))[1]})
    pos, neg = [r for r in rows if r["truth"]], [r for r in rows if not r["truth"]]
    rate = lambda xs: round(sum(not r["found"] for r in xs) / len(xs), 3) if xs else None  # noqa: E731
    by = lambda key: {k: {"n": len(xs), "false_missing": sum(not r["found"] for r in xs), "rate": rate(xs)}  # noqa: E731
                      for k in dict.fromkeys(r[key] for r in pos) for xs in [[r for r in pos if r[key] == k]]}
    near = [r for r in neg if r["kind"] == "absent_near"]
    return {"embed": embed, "rich": rich, "n_cv": len(cases), "n_present": len(pos), "n_absent": len(neg),
            "false_present_far": [sum(r["found"] for r in neg if r["kind"] == "absent"), len(neg) - len(near)],
            "false_present_near": [sum(r["found"] for r in near), len(near)],
            "false_missing": sum(not r["found"] for r in pos), "false_missing_rate": rate(pos),
            "false_present": sum(r["found"] for r in neg), "false_present_rate": round(sum(r["found"] for r in neg) / len(neg), 3),
            "by_kind": by("kind"), "by_lang": by("lang"), "found_by": dict(Counter(r["how"] for r in pos if r["found"])), "rows": rows}


def to_md(d: dict) -> str:
    L = [f"# Báo \"chưa thấy trong CV\" nhầm ({'có' if d['embed'] else 'KHÔNG'} bước so nghĩa bge-m3)", "",
         f"{d['n_cv']} CV tổng hợp, {d['n_present']} cặp kỹ năng JD có trong CV (nhãn theo cách xây dựng, cặp do LLM viết), "
         f"{d['n_absent']} kỹ năng không có trong CV.", "",
         f"- Báo \"chưa thấy\" nhầm: **{d['false_missing']}/{d['n_present']} = {d['false_missing_rate']:.1%}**",
         f"- Báo \"đã có\" nhầm: **{d['false_present']}/{d['n_absent']} = {d['false_present_rate']:.1%}** "
         f"(khác nghề {d['false_present_far'][0]}/{d['false_present_far'][1]}, cùng nghề {d['false_present_near'][0]}/{d['false_present_near'][1]})"
         + ("; hồ sơ đã parse = công cụ + cả 8 kỹ năng CV có" if d["rich"] else ""),
         f"- Cặp bắt được nhờ: {', '.join(f'{k} {v}' for k, v in d['found_by'].items())}", "",
         "| Kiểu diễn đạt | Số cặp | Báo nhầm \"chưa thấy\" | Tỉ lệ |", "|---|---|---|---|"]
    L += [f"| {k} | {v['n']} | {v['false_missing']} | {v['rate']:.0%} |" for k, v in d["by_kind"].items()]
    L += ["", "| Ngôn ngữ CV | Số cặp | Báo nhầm \"chưa thấy\" | Tỉ lệ |", "|---|---|---|---|"]
    L += [f"| {k} | {v['n']} | {v['false_missing']} | {v['rate']:.0%} |" for k, v in d["by_lang"].items()]
    L += ["", "## Cặp bị báo \"chưa thấy\" nhầm", "", "| CV | Kiểu | Kỹ năng JD | Câu CV |", "|---|---|---|---|"]
    L += [f"| {r['cv']} | {r['kind']} | {r['skill']} | {r['line']} |" for r in d["rows"] if r["truth"] and not r["found"]]
    L += ["", "## Kỹ năng không có bị báo \"đã có\"", "", "| CV | Kỹ năng JD | Bằng chứng máy nêu |", "|---|---|---|"]
    L += [f"| {r['cv']} | {r['skill']} ({r['kind']}) | {r['evidence']} |" for r in d["rows"] if not r["truth"] and r["found"]]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-embed", action="store_true")
    ap.add_argument("--rich", action="store_true")
    a = ap.parse_args()
    cases = json.loads((HERE / "false_missing_cases.json").read_text(encoding="utf-8"))
    d = run(cases, embed=not a.no_embed, rich=a.rich)
    bad = [r["skill"] for r in d["rows"] if r["kind"] in ("verbatim", "vi_verbatim") and not r["found"]]
    assert not bad, f"mẫu đối chứng nguyên văn phải khớp hết: {bad}"
    OUT.mkdir(parents=True, exist_ok=True)
    name = "false_missing" + ("_noembed" if a.no_embed else "") + ("_rich" if a.rich else "")
    (OUT / f"{name}.json").write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / f"{name}.md").write_text(to_md(d), encoding="utf-8")
    print(to_md(d).split("## ")[0])


if __name__ == "__main__":
    main()
