"""
build_skill_synonyms.py
------------------------
OFFLINE: bảng "kỹ năng job -> cách viết tương đương trong CV" cho explain.text_evidence (không tốn gì lúc chạy).
Lấy N kỹ năng job hay gặp nhất trong data/cache/job_skills.jsonl (sau normalize + filter_requirements), nhờ LLM thầy
nêu 3-5 cụm NGẮN, CỤ THỂ mà CV sẽ viết khi có kỹ năng đó. Bỏ cụm quá chung / dài / chỉ là chính kỹ năng.

CHẠY (từ src/):  python -m agent.build_skill_synonyms [--n 1000] [--model qwen3:4b-instruct-2507-q4_K_M] [--limit 20]
ĐẦU RA: data/skill_synonyms.json  (chạy lại thì tiếp tục từ bảng đã có)
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from agent.explain import JOB_SKILLS_CACHE, _STOP, filter_requirements, llm_json, normalize_skills

OUT = Path(__file__).resolve().parents[2] / "data" / "skill_synonyms.json"
BATCH = 8
_PROMPT = """For each job-requirement skill below, list 3-5 SHORT, SPECIFIC phrases (1-4 words each) that a resume would
contain as evidence the candidate has that skill, using different wording than the skill itself (action + object, tool
names, typical duties). Skip phrases that could fit many unrelated skills (e.g. "managed", "worked with", "team").
Return JSON: {{"synonyms": {{"<skill>": ["phrase", ...], ...}}}}

Skills:
{skills}"""


def top_skills(n: int) -> list[str]:
    c = Counter()
    for line in JOB_SKILLS_CACHE.open(encoding="utf-8"):
        for s in set(filter_requirements(normalize_skills(json.loads(line)["skills"]))):
            c[" ".join(s.lower().split())] += 1
    return [s for s, _ in c.most_common(n)]


def clean(skill: str, phrases) -> list[str]:
    words = lambda p: [w for w in re.findall(r"[a-z0-9+#]+", p.lower()) if w not in _STOP]  # noqa: E731
    out = []
    for p in phrases if isinstance(phrases, list) else []:
        p = " ".join(str(p).lower().split())
        if 1 <= len(p.split()) <= 4 and len(words(p)) >= 1 and p != skill and p not in out:
            out.append(p)
    return out[:5]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--model", default="qwen3:4b-instruct-2507-q4_K_M")
    ap.add_argument("--limit", type=int, default=0, help="chỉ làm N kỹ năng đầu (thử)")
    a = ap.parse_args()
    table = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    todo = [s for s in top_skills(a.n) if s not in table][: a.limit or None]
    for i in range(0, len(todo), BATCH):
        part = todo[i:i + BATCH]
        try:
            out, _, sec = llm_json(_PROMPT.format(skills="\n".join(f"- {s}" for s in part)), a.model)
        except Exception as e:
            print(f"lỗi lô {i}: {type(e).__name__}: {e}")
            continue
        syn = {" ".join(k.lower().split()): v for k, v in (out.get("synonyms") or {}).items()}
        for s in part:
            if cl := clean(s, syn.get(s)):
                table[s] = cl
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(table, ensure_ascii=False, indent=0), encoding="utf-8")
        print(f"{i + len(part)}/{len(todo)} ({sec:.0f}s) bảng {len(table)} mục", flush=True)


if __name__ == "__main__":
    main()
