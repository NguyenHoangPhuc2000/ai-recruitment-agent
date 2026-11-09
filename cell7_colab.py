SUFFIX = re.compile(r"\s+(?:skills?|experience|knowledge|proficiency|abilit(?:y|ies))$", re.I)   # như agent/explain.py
STOP = {"and", "or", "of", "the", "a", "an", "in", "with", "for", "to", "skills", "skill", "experience",
        "knowledge", "ability", "strong", "proficiency", "years", "year", "degree"}                 # như eval_explain.grounded

def parse_json(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        return json.loads(m.group()) if m else None
    except json.JSONDecodeError:
        return None

def clean_skills(items):
    out, seen = [], set()
    for s in items or []:
        s = SUFFIX.sub("", str(s).strip(" .;:-")).strip()
        if s and len(s) <= 60 and s.lower() not in seen:
            seen.add(s.lower()); out.append(s)
    return out[:12]

def grounded(skill, text):
    words = [w for w in re.findall(r"[a-z0-9+#]+", skill.lower()) if w not in STOP and len(w) > 1]
    return bool(words) and any(re.search(rf"(?<!\w){re.escape(w)}(?!\w)", text, re.I) for w in words)

# --- như agent/hr_reasoning.py ---
def _key(s): return re.sub(r"[^a-z0-9]", "", str(s).casefold())
def allowed_terms(f):
    out = list(f.get("cv_skills") or []) + [f.get("cv_title") or "", f.get("job_title") or ""]
    out += [f.get(k) or "" for k in ("job_level", "current_level", "next_level")]
    out += [s for s, _ in f.get("matched") or []] + [e for _, e in f.get("matched") or []] + list(f.get("missing") or [])
    for g in f.get("gaps") or []: out += [g["skill"]] + list(g.get("jobs") or [])
    for p in f.get("paths") or []: out += [p["title"]] + list(p.get("has") or []) + list(p.get("needs") or [])
    return [x for x in out if x]
_VOC = [(t, t.casefold(), _key(t)) for t in VOCAB if len(_key(t)) >= 4]   # tính một lần
def grounding_violations(text, f):
    allowed = " | ".join(_key(x) for x in allowed_terms(f)); low = text.casefold()
    # `tl in low` loại nhanh phần lớn từ vựng trước khi chạy regex (kết quả y hệt bản cũ, nhanh ~300 lần)
    return [t for t, tl, k in _VOC if tl in low and k not in allowed and re.search(rf"(?<!\w){re.escape(tl)}(?!\w)", low)]
VI = re.compile(r"[ăâđêôơưàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ]", re.I)
HR_KEY = {"explain": "summary", "career": "advice"}
HR_MAXW = {"explain": 90, "career": 130}
def hr_text(raw, task):
    out = parse_json(raw)
    val = str((out or {}).get(HR_KEY[task]) or "").strip()
    return val or None
def hr_ok(text, h):
    if not text: return "rỗng / JSON lỗi"
    if len(text.split()) > HR_MAXW[h["task"]]: return "quá dài"
    if not VI.search(text): return "không phải tiếng Việt"
    if grounding_violations(text, h["facts"]): return "nhắc kỹ năng ngoài dữ kiện"
    return ""

# Nhiệm vụ 2
teacher = {d["job_id"]: d for d in map(json.loads, open(TEACHER_FILE, encoding="utf-8"))}
labeled = []
for j in jobs:
    out = parse_json((teacher.get(j["job_id"]) or {}).get("raw"))
    skills = [s for s in clean_skills((out or {}).get("required_skills")) if grounded(s, j["job_text"])]
    if len(skills) >= 3: labeled.append({**j, "skills": skills})
js_val, js_train = labeled[:N_VAL_JOBS], labeled[N_VAL_JOBS:]

# Nhiệm vụ 3–4
thr = {d["id"]: d for d in map(json.loads, open(TEACHER_HR, encoding="utf-8"))}
hr_good, why = [], {}
print(f"Bắt đầu xử lý {len(hr)} mẫu HR...")
for i, h in enumerate(hr):
    if i % 100 == 0:
        print(f"Đang xử lý mẫu {i}/{len(hr)}: id={h['id']}, task={h['task']}...")
    text = hr_text((thr.get(h["id"]) or {}).get("raw"), h["task"])
    reason = hr_ok(text, h)
    if reason:
        why[(h["task"], reason)] = why.get((h["task"], reason), 0) + 1; continue
    hr_good.append({**h, "answer": text})
teacher_faithful = {t: 1 - sum(n for (tt, r), n in why.items() if tt == t and r == "nhắc kỹ năng ngoài dữ kiện") / max(1, sum(x["task"] == t for x in hr))
                    for t in ("explain", "career")}
print("Kỹ năng job:", len(labeled), "job; HR giữ", len(hr_good), "/", len(hr), "| bỏ:", why)
print("Thầy trung thực (không nhắc kỹ năng ngoài dữ kiện):", teacher_faithful)
ex_good = [x for x in hr_good if x["task"] == "explain"]; ca_good = [x for x in hr_good if x["task"] == "career"]
ex_val, ex_train = ex_good[:N_VAL_EXPLAIN], ex_good[N_VAL_EXPLAIN:]
ca_val, ca_train = ca_good[:N_VAL_CAREER], ca_good[N_VAL_CAREER:]
print("Ví dụ giải thích:", ex_good[0]["answer"]); print("Ví dụ tư vấn:", ca_good[0]["answer"])

def msg(user, answer=None):
    m = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    return m + ([{"role": "assistant", "content": answer}] if answer is not None else [])
def js_msg(x, with_answer=True):
    return msg(x["student_prompt"], json.dumps({"required_skills": x["skills"]}, ensure_ascii=False) if with_answer else None)
def hr_msg(x, with_answer=True):
    return msg(x["prompt"], json.dumps({HR_KEY[x["task"]]: x["answer"]}, ensure_ascii=False) if with_answer else None)

train_rows = ([{"messages": d["messages"]} for d in cv_train] + [{"messages": js_msg(x)} for x in js_train]
              + [{"messages": hr_msg(x)} for x in ex_train + ca_train])
random.Random(7).shuffle(train_rows)
print(f"Train trộn: {len(train_rows)} mẫu = {len(cv_train)} CV + {len(js_train)} job + {len(ex_train)} giải thích + {len(ca_train)} tư vấn")