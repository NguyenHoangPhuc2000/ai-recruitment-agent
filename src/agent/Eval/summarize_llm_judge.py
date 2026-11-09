"""
summarize_llm_judge.py
-----------------------
Tổng hợp kết quả chấm LLM-as-judge cho cặp model cũ (cv2job-core) vs mới (cv2job-core-v3-8b).
Đầu vào: results/llm_judge_pack/answer_key.json (khoá A/B -> model) + raw/*.txt (CSV các giám khảo trả về).
Các file raw/gemini|deepseek|gpt-{1,2}.txt là output thô của chat; raw/claude.txt là điểm Claude chấm (cùng định dạng).

CHẠY (từ src/):  python -m agent.Eval.summarize_llm_judge
Không cần Ollama / DB.

LƯU Ý: tất cả giám khảo là LLM, không phải người; báo cáo phải ghi "LLM-as-judge".
"""

from __future__ import annotations

import itertools
import json
import re
import statistics as st
from pathlib import Path

_DIR = Path(__file__).resolve().parent / "results" / "llm_judge_pack"
JUDGES = {"Gemini": ["gemini-1", "gemini-2"], "DeepSeek": ["deepseek-1", "deepseek-2"],
          "GPT": ["gpt-1", "gpt-2"], "Claude": ["claude"]}
EXTERNAL = ["Gemini", "DeepSeek", "GPT"]


def parse(stems):
    """Đọc CSV (điểm từng câu + lượt chọn); lượt chọn có thể nằm xen kẽ, nên đọc theo từng dòng."""
    ratings, picks = {}, {}
    for stem in stems:
        for line in (_DIR / "raw" / f"{stem}.txt").read_text(encoding="utf-8").splitlines():
            m = re.match(r"^(P\d+-(?:J\d|C)-[AB]),(\d),(\d),(\d)", line.strip())
            if m:
                ratings[m.group(1)] = {"dung": int(m.group(2)), "ich": int(m.group(3)), "bia": int(m.group(4))}
                continue
            m = re.match(r"^(P\d+-(?:J\d|C)),(A|B|hoa)\s*$", line.strip())
            if m:
                picks[m.group(1)] = m.group(2)
    return ratings, picks


def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(k) / n) * (b.count(k) / n) for k in set(a) | set(b))
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def main():
    key = json.loads((_DIR / "answer_key.json").read_text(encoding="utf-8"))["A_B_mapping"]
    data = {n: parse(s) for n, s in JUDGES.items()}
    for n, (r, p) in data.items():
        print(f"{n:9} điểm {len(r)}/120, lượt chọn {len(p)}/60")

    def ids(kind, model):
        return [f"{p}-{ab}" for p, m in key.items() for ab in "AB" if m[ab] == model and p.endswith("-C") == (kind == "ca")]

    print("\nĐiểm trung bình: đúng / hữu ích / %bịa  (thang 1-3; cũ -> mới)")
    for kind, name in (("ex", "Giải thích (n=50)"), ("ca", "Tư vấn (n=10)")):
        print(name)
        for n, (r, _) in data.items():
            cells = []
            for model in ("cu", "moi"):
                i = ids(kind, model)
                cells.append(f"{st.mean(r[x]['dung'] for x in i):.2f}/{st.mean(r[x]['ich'] for x in i):.2f}/"
                             f"{100 * st.mean(r[x]['bia'] for x in i):.0f}%")
            print(f"  {n:9} cũ {cells[0]:>14}   mới {cells[1]:>14}")

    print("\nCâu tốt hơn (mới / cũ / hoà), 60 mục")
    for n, (_, p) in data.items():
        w = sum(1 for k, v in p.items() if v != "hoa" and key[k][v] == "moi")
        l = sum(1 for k, v in p.items() if v != "hoa" and key[k][v] == "cu")
        print(f"  {n:9} {w:2} / {l:2} / {sum(v == 'hoa' for v in p.values()):2}")
    tally = {"moi": 0, "cu": 0, "hoa": 0}
    for k in key:
        s = sum((1 if key[k][data[n][1][k]] == "moi" else -1) for n in EXTERNAL if data[n][1].get(k) in ("A", "B"))
        tally["moi" if s > 0 else "cu" if s < 0 else "hoa"] += 1
    print(f"  Đa số 3 giám khảo ngoài: mới {tally['moi']} / cũ {tally['cu']} / hoà {tally['hoa']}")

    print("\nĐồng thuận (kappa: đúng / hữu ích / lượt chọn)")
    for x, y in itertools.combinations(data, 2):
        (rx, px), (ry, py) = data[x], data[y]
        ii = [i for i in rx if i in ry]
        pp = [k for k in key if k in px and k in py]
        print(f"  {x:9} vs {y:9} {kappa([rx[i]['dung'] for i in ii], [ry[i]['dung'] for i in ii]):5.2f} / "
              f"{kappa([rx[i]['ich'] for i in ii], [ry[i]['ich'] for i in ii]):5.2f} / "
              f"{kappa([px[k] for k in pp], [py[k] for k in pp]):5.2f}")


if __name__ == "__main__":
    main()
