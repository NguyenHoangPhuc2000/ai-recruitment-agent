from __future__ import annotations
import argparse
import json
import random
from pathlib import Path
from typing import Dict, List

import pandas as pd

import agent.graph.nodes  # noqa: F401  (sys.path cho embeddings/, parsers/)

_SRC = Path(__file__).resolve().parents[1]
OUT_DIR = _SRC.parent / "data" / "sft"
SYSTEM = "You are an information extraction model for a recruitment assistant. Answer with JSON only."


# --------------------------------------------------------------------------
# cv_parse
# --------------------------------------------------------------------------
def cv_text(rec: Dict) -> str:
    """Text CV theo 2 layout giống synth_cvs.render_pdf (thứ tự đọc của text layer / OCR)."""
    summary = (f"{rec['title']} with {rec['years_experience']} years of experience in the "
               f"{rec['category'].replace('-', ' ').lower()} field. Proven record of delivering results for "
               f"{rec['employer']} and other organizations.")
    skills = ", ".join(rec["skills"])
    edu = f"{rec['education_text']}\n{rec['university']}, {rec['grad_year']}"
    if rec["template"] == "single":
        parts = [rec["name"], rec["title"], f"{rec['email']} | {rec['phone']} | {rec['city']}", "Summary", summary,
                 "Skills", skills, "Experience", rec["employer"], rec["experience_text"], "Education", edu]
    else:
        parts = ["Contact", f"Email: {rec['email']}", f"Phone: {rec['phone']}", rec["city"], "Skills", skills,
                 "Education", edu, rec["name"], rec["title"], "Profile", summary, "Work Experience",
                 rec["employer"], rec["experience_text"]]
    return "\n".join(parts)


def ocr_noise(text: str, rng: random.Random, p: float = 0.02) -> str:
    """Nhiễu giống PP-OCR: mất dấu cách, nhầm ký tự gần giống, gộp dòng."""
    swaps = {"l": "1", "O": "0", "o": "0", "I": "l", "S": "5", "rn": "m"}
    out = []
    for ch in text:
        r = rng.random()
        if ch == " " and r < p * 3:
            continue
        if ch in swaps and r < p:
            out.append(swaps[ch])
            continue
        if ch == "\n" and r < 0.15:
            out.append(" ")
            continue
        out.append(ch)
    return "".join(out)


def build_cv_parse(n: int, seed: int, noise_ratio: float, val_ratio: float = 0.1,
                   test_n: int = 60, test_seed: int = 42) -> Dict[str, List[Dict]]:
    """Trả {"train": [...], "val": [...]}. Bỏ các dòng Resume.csv mà bộ eval (synth_cvs: sample(test_n, seed))
    đã dùng; tách train/val theo dòng nguồn TRƯỚC, chỉ chèn nhiễu OCR vào train (val sạch như eval thật)."""
    from faker import Faker

    from parsers.cv_ocr.synth_cvs import RESUME_CSV, make_record
    from parsers.cv_parser import _PROMPT
    from security.cv_guard import UNTRUSTED_NOTICE, wrap_untrusted

    rng, fake = random.Random(seed), Faker("en_US")
    Faker.seed(seed)
    df = pd.read_csv(RESUME_CSV).dropna(subset=["Resume_str", "Category"])
    df = df.drop(index=df.sample(test_n, random_state=test_seed).index)
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    n_val = max(1, int(len(df) * val_ratio))
    sources = {"val": df.iloc[:n_val], "train": df.iloc[n_val:]}
    sizes = {"val": max(1, int(n * val_ratio)), "train": n - max(1, int(n * val_ratio))}
    out = {}
    for split, src in sources.items():
        out[split] = _cv_parse_rows(src.sample(sizes[split], replace=sizes[split] > len(src), random_state=seed)
                                    .reset_index(drop=True), rng, fake, noise_ratio if split == "train" else 0.0,
                                    make_record, _PROMPT, UNTRUSTED_NOTICE, wrap_untrusted)
    return out


def _cv_parse_rows(rows, rng, fake, noise_ratio, make_record, _PROMPT, UNTRUSTED_NOTICE, wrap_untrusted) -> List[Dict]:
    data = []
    for i, row in rows.iterrows():
        rec = make_record(i, row, rng, fake)
        rec["template"] = rng.choice(["single", "sidebar"])
        text = cv_text(rec)
        if rng.random() < noise_ratio:
            text = ocr_noise(text, rng)
        target = {"name": rec["name"], "email": rec["email"], "phone": rec["phone"], "title": rec["title"],
                  "years_experience": rec["years_experience"], "education": rec["education_text"],
                  "skills": rec["skills"]}
        data.append({"task": "cv_parse", "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": _PROMPT.format(notice=UNTRUSTED_NOTICE, cv=wrap_untrusted(text))},
            {"role": "assistant", "content": json.dumps(target, ensure_ascii=False)}]})
    return data


# --------------------------------------------------------------------------
# job_skills (chưng cất từ teacher)
# --------------------------------------------------------------------------
def build_job_skills(jobs_path: Path, teacher: str, min_skills: int = 3) -> List[Dict]:
    from agent.Eval.eval_explain import grounded
    from agent.explain import _JOB_SKILLS_PROMPT, MAX_JOB_CHARS, extract_job_skills

    data, kept, total = [], 0, 0
    for job in map(json.loads, jobs_path.open(encoding="utf-8")):
        total += 1
        try:
            skills, _, _ = extract_job_skills(job, teacher)
        except Exception as e:
            print(f"  bỏ job {job.get('job_id')}: {type(e).__name__}")
            continue
        text = f"{job.get('title', '')} {job.get('description', '')}"
        skills = [s for s in skills if grounded(s, text)]
        if len(skills) < min_skills:
            continue
        kept += 1
        prompt = _JOB_SKILLS_PROMPT.format(title=job.get("title", ""),
                                           description=(job.get("description") or "")[:MAX_JOB_CHARS])
        data.append({"task": "job_skills", "job_id": job.get("job_id"), "messages": [
            {"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt},
            {"role": "assistant", "content": json.dumps({"required_skills": skills}, ensure_ascii=False)}]})
        print(f"  {kept}/{total} job giữ lại", flush=True)
    return data


# --------------------------------------------------------------------------
# fit (benchmark tiếng Anh có sẵn, nhãn người)
# --------------------------------------------------------------------------
BENCH = "cnamuangtoun/resume-job-description-fit"
BENCH_DIR = _SRC.parent / "data" / "benchmark"


def load_bench(split: str) -> pd.DataFrame:
    path = BENCH_DIR / f"{split}.parquet"
    if not path.exists():
        import urllib.request
        BENCH_DIR.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(f"https://huggingface.co/api/datasets/{BENCH}/parquet/default/{split}/0.parquet", path)
    return pd.read_parquet(path)


def build_fit(val_ratio: float, seed: int) -> Dict[str, List[Dict]]:
    """train / val tách từ split train THEO JD (test chính thức không chung JD nào với train, nhưng chung CV),
    test = split test chính thức, chỉ dùng chấm một lần."""
    from agent.fit import fit_prompt

    def rows(df: pd.DataFrame) -> List[Dict]:
        return [{"task": "fit", "jd_id": int(j), "label": r.label, "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": fit_prompt(r.resume_text, r.job_description_text)},
            {"role": "assistant", "content": json.dumps({"fit": r.label})}]}
            for j, r in zip(df["jd_id"], df.itertuples())]

    out = {}
    for split in ("train", "test"):
        df = load_bench(split)
        df["jd_id"] = df.groupby("job_description_text", sort=False).ngroup()
        if split == "test":
            out["test"] = rows(df)
            continue
        jds = list(df["jd_id"].unique())
        random.Random(seed).shuffle(jds)
        val_jds = set(jds[:max(1, int(len(jds) * val_ratio))])
        out["val"], out["train"] = rows(df[df.jd_id.isin(val_jds)]), rows(df[~df.jd_id.isin(val_jds)])
    out["train"] = balance(out["train"], seed)  # chỉ train; val / test giữ phân bố thật
    return out


def balance(data: List[Dict], seed: int) -> List[Dict]:
    """Lặp lại ngẫu nhiên mẫu của các nhãn ít hơn cho bằng nhãn nhiều nhất (No Fit gấp đôi mỗi nhãn còn lại)."""
    rng, by = random.Random(seed), {}
    for d in data:
        by.setdefault(d["label"], []).append(d)
    top = max(len(v) for v in by.values())
    return data + [d for lab in sorted(by) for d in rng.choices(by[lab], k=top - len(by[lab]))]


def write_split(data: List[Dict], task: str, val_ratio: float, seed: int) -> None:
    rng = random.Random(seed)
    rng.shuffle(data)
    n_val = max(1, int(len(data) * val_ratio))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, part in (("val", data[:n_val]), ("train", data[n_val:])):
        path = OUT_DIR / f"{task}_{name}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for d in part:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
        print(f"Đã ghi {len(part)} mẫu -> {path}")


def main():
    ap = argparse.ArgumentParser(description="Dựng dữ liệu SFT cho cv_parse / job_skills / fit")
    ap.add_argument("--task", choices=["cv_parse", "job_skills", "fit"], required=True)
    ap.add_argument("--n", type=int, default=2000, help="(cv_parse) số CV sinh")
    ap.add_argument("--noise-ratio", type=float, default=0.5, help="(cv_parse) tỉ lệ mẫu thêm nhiễu OCR")
    ap.add_argument("--jobs", default=str(_SRC / "agent" / "Eval" / "cv2job_jobs.jsonl"), help="(job_skills) jsonl job")
    ap.add_argument("--teacher", default="qwen3:4b")
    ap.add_argument("--val-ratio", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=7)  # khác seed 42 của bộ eval 60 CV ảnh
    a = ap.parse_args()
    if a.task in ("cv_parse", "fit"):
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        parts = (build_cv_parse(a.n, a.seed, a.noise_ratio, a.val_ratio) if a.task == "cv_parse"
                 else build_fit(a.val_ratio, a.seed))
        for name, part in parts.items():
            path = OUT_DIR / f"{a.task}_{name}.jsonl"
            path.write_text("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in part), encoding="utf-8")
            print(f"Đã ghi {len(part)} mẫu -> {path}")
    else:
        write_split(build_job_skills(Path(a.jobs), a.teacher), a.task, a.val_ratio, a.seed)


if __name__ == "__main__":
    main()
