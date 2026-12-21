"""Dữ liệu SFT bản làm lại: 3 nhiệm vụ của LLM lõi, tất cả từ benchmark tiếng Anh công khai có nhãn người.

  fit    : cnamuangtoun/resume-job-description-fit — train trừ 10% JD / 10% JD đó / test chính thức (build_sft_data.build_fit)
  skills : jjzha/skillspan — train / dev / test chính thức; đơn vị = đoạn tin <= 1.500 ký tự, đáp án = cụm skill + knowledge
  cv     : DataTurks resume NER (GitHub, 220 CV) — bỏ trùng, chia lại 70/10/20 (seed); đáp án = name / title / education / skills

  python -m finetune.build_data_v2            -> data/sft_v2/{fit,skills,cv}_{train,val,test}.jsonl
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import urllib.request
from pathlib import Path
from typing import Dict, List

import agent.graph.nodes  # noqa: F401  (sys.path cho parsers/, security/)
from agent.span_tasks import MAX_CV_CHARS, chunk_groups, cv_prompt, dedupe, skills_prompt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "sft_v2"
BENCH = ROOT / "data" / "benchmark"
SYSTEM = "You are an information extraction model for a recruitment assistant. Answer with JSON only."
SEED = 7


def fetch(url: str, path: Path, headers: Dict[str, str] | None = None) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers or {}), timeout=120) as r:
            path.write_bytes(r.read())
    return path


def row(task: str, user: str, answer: Dict, **meta) -> Dict:
    return {"task": task, **meta, "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user},
                                               {"role": "assistant", "content": json.dumps(answer, ensure_ascii=False)}]}


# --------------------------------------------------------------------------
# skills — SkillSpan
# --------------------------------------------------------------------------
def detok(s: str) -> str:
    """SkillSpan đã tách token ("skills , communication"): nối lại dấu câu cho giống văn bản thật lúc chạy."""
    s = re.sub(r" ([.,;:!?%)\]])", r"\1", s)
    return re.sub(r"([(\[$]) ", r"\1", s)


def bio_spans(toks: List[str], tags: List[str]) -> List[str]:
    out, cur = [], []
    for t, g in zip(toks, tags):
        if g == "B":
            if cur:
                out.append(" ".join(cur))
            cur = [t]
        elif g == "I" and cur:
            cur.append(t)
        else:
            if cur:
                out.append(" ".join(cur))
            cur = []
    return out + ([" ".join(cur)] if cur else [])


def build_skills() -> Dict[str, List[Dict]]:
    out = {}
    for split, name in (("train", "train"), ("val", "dev"), ("test", "test")):
        path = fetch(f"https://huggingface.co/datasets/jjzha/skillspan/resolve/main/{name}.json", BENCH / "skillspan" / f"{name}.json")
        posts: Dict[str, List] = {}
        for r in map(json.loads, path.open(encoding="utf-8")):
            spans = bio_spans(r["tokens"], r["tags_skill"]) + bio_spans(r["tokens"], r["tags_knowledge"])
            posts.setdefault(f"{r['source']}:{r['idx']}", []).append((detok(" ".join(r["tokens"])), [detok(s) for s in spans]))
        rows = []
        for pid, sents in posts.items():
            lines = [s for s, _ in sents]
            for k, g in enumerate(chunk_groups(lines)):
                text = "\n".join(lines[i] for i in g)
                gold = dedupe([sp for i in g for sp in sents[i][1]])
                rows.append(row("skills", skills_prompt(text), {"skills": gold}, post=pid, chunk=k, source=pid.split(":")[0]))
        out[split] = rows
    return out


# --------------------------------------------------------------------------
# cv — DataTurks resume NER
# --------------------------------------------------------------------------
_YEARS = re.compile(r"\((?:less than )?\d*\+?\s*(?:years?|months?)\)", re.I)


def split_skills(texts: List[str]) -> List[str]:
    """Nhãn Skills là cả khối ("C, C++, Java\n• Oracle (Less than 1 year)") -> từng mục ngắn."""
    items = []
    for t in texts:
        for part in re.split(r"[\n•,;|]| - ", _YEARS.sub("", t)):
            part = part.strip(" .:-*·\t")
            if part and len(part) <= 60 and len(part.split()) <= 6:
                items.append(part)
    return dedupe(items)


def cv_target(rec: Dict) -> Dict:
    """Mỗi nhãn lấy lần xuất hiện ĐẦU TIÊN trong phần CV model được đọc (start < MAX_CV_CHARS)."""
    pts = sorted((p["start"], lab, p["text"]) for a in rec["annotation"] for lab in a["label"] for p in a["points"]
                 if p["start"] < MAX_CV_CHARS)
    first = lambda lab: next((" ".join(t.split()) for _, l, t in pts if l == lab and t.strip()), None)
    return {"name": first("Name"), "title": first("Designation"), "education": first("Degree"),
            "skills": split_skills([t for _, l, t in pts if l == "Skills"])}


def build_cv() -> Dict[str, List[Dict]]:
    api = "https://api.github.com/repos/DataTurks-Engg/Entity-Recognition-In-Resumes-SpaCy/contents/"
    recs, seen = [], set()
    for f in ("traindata.json", "testdata.json"):
        path = fetch(api + f, BENCH / "dataturks" / f, {"Accept": "application/vnd.github.raw"})
        for line in path.open(encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            key = hashlib.md5(" ".join(r["content"].split()).encode("utf-8")).hexdigest()
            if key not in seen:  # bỏ CV trùng (1 CV có ở cả train lẫn test của bản gốc, vài CV lặp trong train)
                seen.add(key)
                recs.append((key, r))
    random.Random(SEED).shuffle(recs)
    n = len(recs)
    cut = {"train": recs[:int(n * .7)], "val": recs[int(n * .7):int(n * .8)], "test": recs[int(n * .8):]}
    return {s: [row("cv", cv_prompt(r["content"]), cv_target(r), id=k) for k, r in part] for s, part in cut.items()}


def main():
    from finetune.build_sft_data import build_fit

    OUT.mkdir(parents=True, exist_ok=True)
    for task, parts in (("fit", build_fit(0.1, SEED)), ("skills", build_skills()), ("cv", build_cv())):
        for split, rows in parts.items():
            text = "".join(json.dumps(d, ensure_ascii=False) + "\n" for d in rows)
            (OUT / f"{task}_{split}.jsonl").write_text(text, encoding="utf-8", newline="\n")
            print(f"{task:6s} {split:5s} {len(rows):5d}  md5 {hashlib.md5(text.encode('utf-8')).hexdigest()[:8]}")


if __name__ == "__main__":
    main()
