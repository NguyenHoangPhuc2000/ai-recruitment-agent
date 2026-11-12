"""
report_coverage.py
-------------------
Gom coverage của pytest theo gói, tách code chạy trong sản phẩm (agent / web / parsers / security / main.py...) khỏi
script đánh giá, crawler, fine-tune, baseline (không chạy khi người dùng dùng web nên unit test không nhắm tới).

CHẠY (từ gốc repo):
  python -m pytest tests -q --cov=src --cov-report=json:src/agent/Eval/results/coverage/coverage.json
  python src/agent/Eval/report_coverage.py
ĐẦU RA: src/agent/Eval/results/coverage/coverage.md
"""

import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "results" / "coverage"
RUNTIME = ("agent", "web", "parsers", "security", "src/*.py", "embeddings", "llm_client")


def group(path: str) -> str:
    if "/Eval/" in path:
        return "Eval (script đánh giá)"
    p = path.split("/")
    return p[1] if len(p) > 2 else "src/*.py"


def main():
    files = json.loads((OUT / "coverage.json").read_text(encoding="utf-8"))["files"]
    files = {k.replace("\\", "/"): v["summary"] for k, v in files.items()}
    g = {}
    for f, s in files.items():
        a = g.setdefault(group(f), [0, 0])
        a[0] += s["num_statements"]
        a[1] += s["covered_lines"]
    rt = [k for k in g if k in RUNTIME]
    n, c = sum(g[k][0] for k in rt), sum(g[k][1] for k in rt)
    tn, tc = sum(v[0] for v in g.values()), sum(v[1] for v in g.values())
    L = ["# Coverage của unit / integration test", "",
         f"{len(files)} file trong `src/`. Toàn bộ: **{tc / tn:.0%}** ({tc}/{tn} dòng). "
         f"Chỉ code chạy trong sản phẩm ({', '.join(sorted(rt))}): **{c / n:.0%}** ({c}/{n} dòng).", "",
         "| Gói | Dòng lệnh | Coverage | Chạy trong sản phẩm |", "|---|---|---|---|"]
    for k, (sn, sc) in sorted(g.items(), key=lambda x: -x[1][0]):
        L.append(f"| {k} | {sn} | {sc / sn:.0%} | {'có' if k in rt else 'không'} |")
    low = sorted(((f, s) for f, s in files.items() if group(f) in rt and s["num_statements"] > 60),
                 key=lambda x: x[1]["percent_covered"])[:10]
    L += ["", "File chạy trong sản phẩm có coverage thấp nhất (> 60 dòng):", "",
          "| File | Dòng | Coverage |", "|---|---|---|"]
    L += [f"| `{f}` | {s['num_statements']} | {s['percent_covered']:.0f}% |" for f, s in low]
    (OUT / "coverage.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
