"""
explain.py
-----------
Giải thích gợi ý việc làm (CV -> Job) theo kiểu "LLM trích, code suy luận":

  1. extract_job_skills : extractor legacy; requirements V3 có cấu trúc được bật riêng bằng CV2JOB_REQUIREMENTS_V3=1.
  2. SkillMatcher        : so từng kỹ năng job với CV — khớp nếu (a) có nguyên văn trong CV, hoặc
                           (b) cosine bge-m3 với một kỹ năng trong CV >= threshold. Còn lại = thiếu.
                           "Khớp" và "thiếu" do code tính nên không thể mâu thuẫn nhau.
  3. verbalize           : (tuỳ chọn) LLM viết 1 câu tiếng Việt CHỈ từ các dữ kiện đã kiểm ở bước 1-2.

Lý do thiết kế: chạy thật cho thấy qwen2.5:3b khi tự so CV với JD đã gọi kỹ năng ứng viên có là "thiếu".
So sánh các cách ở agent/Eval/eval_explain.py.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# qwen2.5:3b (2026-10-12): 2,9 s/job, 100% GPU, đã nạp sẵn từ bước parse CV; qwen3:4b 10,6 s/job (3,5 GB, 33% CPU
# trên GPU 4 GB). Kèm prompt v2 + normalize_skills, top-5 cuối P@5 0,92 vs 0,91 (Δ +0,01 [−0,02; +0,04]), nDCG@5 0,654 vs
# 0,669 (Δ −0,015 [−0,08; +0,06]) — eval_search_speed --skill-models qwen3:4b qwen2.5:3b.
DEFAULT_MODEL = os.getenv("CV2JOB_LLM", "qwen2.5:3b")
MATCH_THRESHOLD = 0.72      # cosine bge-m3; quét 0,65–0,85 + nguyên văn trên nhãn fit (Eval/tune_skill_match.py): 0,72 tốt nhất
MAX_JOB_CHARS = 2500
_STRUCTURED_EXACT_WEIGHT = 1.0
_STRUCTURED_SEMANTIC_WEIGHT = 0.5
# Kỹ năng của 1 job không đổi -> cache theo (model, job_id): job đã gặp không phải gọi LLM lại.
JOB_SKILLS_CACHE = Path(__file__).resolve().parents[2] / "data" / "cache" / "job_skills.jsonl"
JOB_REQUIREMENTS_CACHE = Path(__file__).resolve().parents[2] / "data" / "cache" / "job_requirements.jsonl"
_cache_lock = threading.Lock()
_file_lock = threading.Lock()
_cache: Optional[Dict[str, List[str]]] = None
_requirements_cache: Optional[Dict[str, Dict[str, Any]]] = None
# Số lời gọi LLM trích kỹ năng chạy cùng lúc (Ollama gộp thành batch trên GPU). cv2job-core, RTX 3050 4 GB, 2026-10-14:
# 1 luồng 3,4 s/job, 2 luồng 1,8 s/job, 4 luồng 1,6 s/job (cần Ollama nhận song song: OLLAMA_NUM_PARALLEL mặc định đủ).
# Env CV2JOB_LLM_PARALLEL=1 để chạy tuần tự như cũ. A/B 8 nhóm × 10 job: agent/Eval/bench_skill_step.py.
LLM_PARALLEL = max(1, int(os.getenv("CV2JOB_LLM_PARALLEL", "4")))
# Vector bge-m3 của cụm kỹ năng job (SkillMatcher.warm): encode CPU ~50 ms/cụm, ~85% thời gian bước kỹ năng khi mọi
# job đã có kỹ năng trong cache (4,9 s -> 0,7 s / 10 job). Lưu trong bộ nhớ + Postgres (bảng skill_phrase_emb).
EMB_LABEL = os.getenv("EMBEDDING_MODEL_NAME", "BAAI/bge-m3")
_vec_cache: Dict[str, np.ndarray] = {}
MAX_VEC_CACHE = 20000
_vec_lock = threading.Lock()
_encode_lock = threading.Lock()


def _ensure_paths() -> None:
    """db.py / embedding.py nằm ở src/embeddings và import kiểu phẳng; agent.nodes thiết lập sys.path đó.
    Gọi trước các import đó để explain.py dùng độc lập (ngoài graph) cũng chạy."""
    import agent.nodes  # noqa: F401
_TIMEOUT = 180

_JOB_SKILLS_PROMPT = """Extract the skills, tools, certifications and qualifications REQUIRED by this job posting.
Use short names of 1-4 words (e.g. "Excel", "GAAP", "Forklift certification", "Bachelor degree").
At most 12 items, most important first. Return ONLY JSON: {{"required_skills": ["...", "..."]}}

Job: {title}
{description}

JSON:"""

# v2 cho model không phải qwen3: với prompt trên, qwen2.5:3b trả 99% mục một từ, 38% viết dính ("CustomerService",
# "FoodHandlersCert") hoặc động từ trơn ("Clean", "Report"). Prompt này: 1/92 dính, 11/92 một từ (12 job, 2026-10-12).
_JOB_SKILLS_PROMPT_V2 = """Read this job posting and list what a candidate must HAVE to be hired: skills, tools, certifications,
licenses, degrees. Write each as a short English noun phrase with spaces between words, for example
"Customer service", "Inventory management", "Forklift certification", "Microsoft Excel", "Bachelor degree".
At most 12 items, most important first. Return ONLY JSON: {{"required_skills": ["...", "..."]}}

Job: {title}
{description}

JSON:"""

_JOB_REQUIREMENTS_PROMPT_V3 = """Extract structured requirements from this job description.

Return only JSON matching the provided schema.

{{
  "skills": [
    {{
      "skill": "canonical skill name",
      "jd_evidence": "short exact quote from the job description",
      "aliases": ["specific JD phrase meaning the same skill"],
      "requirement_type": "hard",
      "category": "domain"
    }}
  ],
  "hard_requirements": [
    {{
      "type": "education" | "min_years_experience" | "domain_experience" | "location" | "language",
      "value": "requirement text",
      "jd_evidence": "exact phrase copied from the job description"
    }}
  ]
}}

STRICT RULES:
1. Include only skills and hard requirements explicitly stated in the JD; do not infer them.
2. Keep jd_evidence short and copy it exactly from the JD. Never use text absent from the JD.
3. Use short canonical skill names. Add aliases only when the JD uses a concrete alternative phrase for the same skill.
4. Do not use generic aliases such as "management", "sales", "communication", "leadership", or "teamwork".
5. Classify skills as hard when required and preferred only when explicitly optional/preferred.
6. Exclude generic traits and soft skills unless the JD names a concrete, verifiable competency.
7. Put explicit education, minimum-experience, domain-experience, location, and language constraints in hard_requirements.
8. Return no more than 10 skills and 8 hard requirements. Return empty arrays when none are stated.

Job: {title}
{description}

JSON:"""
_JOB_REQUIREMENTS_SCHEMA = {
    "type": "object",
    "properties": {
        "skills": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "skill": {"type": "string"},
                    "jd_evidence": {"type": "string"},
                    "aliases": {"type": "array", "items": {"type": "string"}},
                    "requirement_type": {"type": "string", "enum": ["hard", "preferred"]},
                    "category": {"type": "string", "enum": ["domain", "tool", "certification", "education", "experience", "compliance"]},
                },
                "required": ["skill", "jd_evidence"],
            },
        },
        "hard_requirements": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "type": {"type": "string", "enum": ["education", "min_years_experience", "domain_experience", "location", "language"]},
                    "value": {"type": "string"},
                    "jd_evidence": {"type": "string"},
                },
                "required": ["type", "value", "jd_evidence"],
            },
        },
    },
    "required": ["skills", "hard_requirements"],
}


def skills_label(model: str = DEFAULT_MODEL) -> str:
    """Nhãn lưu kỹ năng job (khoá cache + cột job_skills_model): model + phiên bản prompt.
    qwen3 giữ prompt gốc và nhãn cũ (= tên model) để dùng lại kết quả đã trích."""
    return model if model.startswith("qwen3") else f"{model}@v2"


_VERBALIZE_PROMPT = """Bạn là cố vấn nghề nghiệp. Viết MỘT câu tiếng Việt (tối đa 40 từ) giải thích vì sao công việc này
phù hợp hoặc chưa phù hợp với ứng viên. CHỈ dùng các dữ kiện dưới đây, không thêm kỹ năng nào khác.

Công việc: {title} ({experience})
Ứng viên: {cv_title}, {years} năm kinh nghiệm
Kỹ năng ứng viên ĐÃ CÓ mà công việc cần: {matched}
Kỹ năng công việc cần mà ứng viên CHƯA THỂ HIỆN: {missing}

Trả về JSON: {{"summary": "..."}}"""


def _has(term: str, text: str) -> bool:
    return bool(term) and re.search(rf"(?<!\w){re.escape(term)}(?!\w)", text, re.IGNORECASE) is not None


# --------------------------------------------------------------------------
# Kỹ năng có trong TOÀN VĂN CV dù diễn đạt khác (LLM-as-judge 2026-10-15: ~2/3 giải thích báo "thiếu" thứ CV đã có,
# vd "Lesson planning" khi CV ghi "planned lessons", "Bachelor degree" khi CV có "B.S.")
# --------------------------------------------------------------------------
_STOP = {"and", "or", "of", "the", "a", "an", "in", "for", "with", "to", "on", "at", "by", "from", "as", "&", "skill",
         "skills", "experience", "knowledge", "ability", "proficiency", "basic", "strong", "advanced", "general",
         # đuôi chung: "GAAP compliance" ~ "in accordance with GAAP", "Audit support" ~ "audits"
         "compliance", "support", "assistance", "practices", "procedures",
         # "Supplier relationship management" ~ mục "Supplier Management" (LLM-as-judge v2, 2026-10-16)
         "relationship", "relationships",
         # tiếng Việt: hư từ + "kỹ năng" / "kinh nghiệm" (như skill / experience)
         "và", "của", "cho", "các", "về", "kỹ", "năng", "kinh", "nghiệm"}

# Bằng chứng semantic chỉ gồm các từ này thì quá chung ("customer service" ≈ mọi việc bán hàng). So theo TỪ đơn:
# bằng chứng được tách thành từ, nên cụm hai từ trong danh sách phải tách ra mới khớp được.
_GENERIC_EVIDENCE_WORDS = {w for t in ("management", "manager", "communication skills", "customer service", "sales",
                                       "leadership", "teamwork", "analysis", "planning", "development", "support")
                           for w in t.split()}


def _has_specific_evidence(evidence: str) -> bool:
    """Chặn bằng chứng semantic quá chung, nhưng không quá khắt khe (chỉ chặn khi MỌI từ đều chung)."""
    tokens = set(re.findall(r"\w+", (evidence or "").lower()))
    return bool(tokens) and not tokens <= _GENERIC_EVIDENCE_WORDS

# -ation ~ -ated / -ating / -ate: "Lead generation" ~ "generated leads" (đo 2026-11-10: 5/6 ca cùng từ khác dạng trượt vì thiếu)
_SUFFIXES = ("ations", "ation", "ating", "ated", "ates", "ate", "ings", "ing", "ments", "ment", "ions", "ion", "ers", "er", "es", "ed", "s")
# sau _stem: customer ~ client, vendor ~ supplier, administered ~ administration, troubleshot ~ troubleshooting
_CANON = {"custom": "client", "vendor": "suppl", "administ": "administr", "troubleshot": "troubleshoot"}
_WORD = re.compile(r"(?:[^\W_]|[+#])+")  # cả chữ có dấu: "đối chiếu" là 2 từ (trước đây [A-Za-z0-9+#] cắt vụn tiếng Việt)

# Viết tắt hay gặp trong JD / CV: kỹ năng ghi đầy đủ ~ CV ghi viết tắt (so phân biệt hoa thường) và ngược lại.
_ABBR = {"accounts payable": "AP", "accounts receivable": "AR", "general ledger": "GL", "profit and loss": "P&L",
         "generally accepted accounting principles": "GAAP", "enterprise resource planning": "ERP", "point of sale": "POS",
         "key performance indicators": "KPI", "standard operating procedures": "SOP", "human resources": "HR",
         "human resources information system": "HRIS", "applicant tracking system": "ATS",
         "search engine optimization": "SEO", "search engine marketing": "SEM", "pay per click": "PPC",
         "customer relationship management": "CRM", "user experience": "UX", "quality assurance": "QA",
         "continuous integration": "CI", "object-oriented programming": "OOP", "machine learning": "ML",
         "natural language processing": "NLP", "business intelligence": "BI", "computer-aided design": "CAD",
         "programmable logic controllers": "PLC", "electronic health records": "EHR", "electronic medical records": "EMR",
         "basic life support": "BLS", "cardiopulmonary resuscitation": "CPR", "individualized education programs": "IEP"}


def _abbr_key(s: str) -> str:
    return " ".join(w.rstrip("s") for w in re.findall(r"[a-z&]+", s.lower()))


_ABBR_BY_FULL = {_abbr_key(k): v for k, v in _ABBR.items()}
_FULL_BY_ABBR = {v.lower(): k for k, v in _ABBR.items()}

# Nhóm đồng nghĩa rõ ràng: kỹ năng khớp regex -> có trong CV nếu có MỘT cụm thay thế (so như text_evidence).
# Từ ghi chú LLM-as-judge v2: MS Office vs "MS Word, Excel, Outlook"; Cash handling vs "Key Cashier"; Cost savings vs
# "reduced costs by 37%"; Insurance verification vs "verify medical benefits and eligibility".
_SYNONYMS = [
    (r"^(?:microsoft |ms )?office(?: suite| applications| programs)?$|^microsoft office suite$|^computer(?: skills| literacy)?$",
     ["microsoft office", "ms office", "office suite", "microsoft word", "ms word", "excel", "outlook", "powerpoint"]),
    (r"^(?:microsoft |ms )?excel$", ["microsoft office", "ms office", "office suite"]),
    (r"^(?:microsoft |ms )?(?:word|outlook|powerpoint)$", ["microsoft office", "ms office", "office suite"]),
    (r"^cash(?:ier)?(?: handling)?$|^cashiering$|^money handling$|^pos(?: system| operation)?s?$",
     ["cash handling", "cashier", "cash register", "cash drawer", "handled cash", "money handling", "point of sale", "pos"]),
    (r"^cost (?:savings?|reduction|control|containment)$",
     ["cost saving", "cost reduction", "reduced cost", "cut cost", "lower cost", "saved budget", "budget saving",
      "control budget", "manage budget"]),
    (r"^insurance (?:verification|eligibility)$",
     ["verify insurance", "insurance eligibility", "verify benefit", "benefit verification", "verify eligibility",
      "eligibility verification"]),
    (r"^(?:client|customer) (?:relationship )?management$|^crm$",
     ["client relation", "client management", "account management", "crm"]),
    (r"^price (?:negotiation|negotiations?)$|^pricing negotiation$",
     ["negotiate pricing", "pricing negotiation", "price negotiation", "negotiated price", "negotiate prices", "negotiation"]),
]


def _stem(w: str) -> str:
    if w.endswith("ies") and len(w) > 5:  # entries -> entry
        w = w[:-3] + "y"
    for _ in range(2):  # cashiering -> cashier -> cashi = cashier -> cashi
        suf = next((x for x in _SUFFIXES if w.endswith(x) and len(w) - len(x) >= 4), None)
        if suf is None:
            break
        w = w[:-len(suf)]
    if len(w) > 4 and w[-1] == w[-2] and w[-1] not in "aeiouls":  # plann -> plan
        w = w[:-1]
    w = w[:-1] if len(w) > 4 and w[-1] in "ei" else w  # schedule -> schedul, reconcili(ation) -> reconcil(ed)
    return _CANON.get(w, w)


@lru_cache(maxsize=16)
def _cv_index(cv_text: str) -> Tuple[List[str], Dict[str, List[int]], List[int]]:
    """(từ, vị trí theo từ gốc, mục của từng từ). Mục = đoạn giữa 2 lần xuống dòng / >= 3 dấu cách (Resume.csv tách
    tiêu đề mục như vậy) -> bằng chứng không ghép chữ của 2 mục ("DESIGNER Summary Visual")."""
    raw, seg = [], []
    # Resume.csv mất ký tự ghép: "MS-o*ce" = "MS-office", "e*ciently" = "efficiently" (ffi -> "*", giữa hai chữ cái)
    cv_text = re.sub(r"(?<=[A-Za-z])\*(?=[A-Za-z])", "ffi", cv_text or "")
    for k, part in enumerate(re.split(r"\n|\s{3,}", cv_text)):
        for w in _WORD.findall(part):
            raw.append(w)
            seg.append(k)
    pos: Dict[str, List[int]] = {}
    for i, w in enumerate(raw):
        pos.setdefault(_stem(w.lower()), []).append(i)
    return raw, pos, seg


# Bằng cấp: viết tắt (B.S., BA, MBA, GED) và bằng cao hơn thì đáp ứng bằng thấp hơn.
# Viết tắt phân biệt hoa thường ("MS Office" không phải thạc sĩ, "I'm a" không phải M.A.).
_DEG_RANK = [("High school", r"(?i:high school|secondary school|diploma)|\bHS\b|\bGED\b"), ("Associate", r"(?i:associate)"),
             ("Bachelor", r"(?i:bachelor|undergraduate)|\bB\.?\s?[AS]\.?(?!\w)|\bB\.?Sc\b|\bBBA\b|\bBDS\b|\bB\.?Eng\b|\bB\.?Tech\b"),
             ("Master", r"(?i:master)|\bM\.[AS]\.?|\bM\.?Sc\b|\bMBA\b|\bM\.?Eng\b"), ("PhD", r"(?i:ph\.?\s?d|doctor)")]
_DEG_ANY = re.compile(r"\b(?:degree|diploma|ged|bachelor|master|associate|ph\.?d|doctorate|mba)\b", re.IGNORECASE)


# Yêu cầu chỉ ghi viết tắt có dấu chấm ("B.S", "M.A"); không nhận "BA" trần (hay là business analyst).
_DEG_ABBR = re.compile(r"\b[BM]\.\s?[AS]\.?(?!\w)|\bB\.?Sc\b|\bM\.?Sc\b|\bBBA\b|\bMBA\b")


def _degree_level(s: str) -> int:
    """Hạng bằng cao nhất nhắc trong s (0 = không có)."""
    return max((i + 1 for i, (_, p) in enumerate(_DEG_RANK) if re.search(p, s)), default=0)


def _phrase_in_cv(phrase: str, cv_text: str, window: int) -> Optional[str]:
    """Mọi từ nội dung của phrase (từ gốc) nằm trong `window` từ của nhau, cùng một mục CV -> đoạn CV đó."""
    words = [_stem(w.lower()) for w in _WORD.findall(phrase) if w.lower() not in _STOP]
    if not words:
        return None
    raw, pos, seg = _cv_index(cv_text)
    if any(w not in pos for w in words):
        return None
    rare = min(words, key=lambda w: len(pos[w]))
    for i in pos[rare]:
        near = [[j for j in pos[w] if abs(j - i) <= window and seg[j] == seg[i]] for w in words]
        if all(near):
            hit = [min(js, key=lambda j: abs(j - i)) for js in near]
            return " ".join(raw[min(hit):max(hit) + 1])
    return None


_SECTION = re.compile(
    r"(?:summary|objective|profile|(?:work |professional )?experience|work history|employment(?: history)?|education|"
    r"projects?|certifications?|(?:technical )?skills?|core competencies|highlights|accomplishments|qualifications|languages|"
    r"kinh nghiệm(?: làm việc)?|học vấn|kỹ năng|dự án|chứng chỉ|mục tiêu|tóm tắt|giới thiệu|hoạt động)\s*:?", re.I)


def cv_section(phrase: str, cv_text: str) -> Optional[str]:
    """Tiêu đề mục CV gần nhất phía trên lần xuất hiện đầu của `phrase` (vd "Experience", "Kỹ năng"); None nếu không thấy
    phrase hoặc phía trên không có tiêu đề. Mục tách như _cv_index (xuống dòng / >= 3 dấu cách của Resume.csv).
    shortcut: chỉ nhận tiêu đề trong _SECTION đứng riêng một đoạn; CV đặt tiêu đề lạ thì không ghi được mục."""
    words = _WORD.findall(phrase or "")
    if not words or not cv_text:
        return None
    m = re.search(r"(?<!\w)" + r"\W+".join(map(re.escape, words)) + r"(?!\w)", cv_text, re.I)
    if not m:
        return None
    for part in reversed(re.split(r"\n|\s{3,}", cv_text[:m.start()])):
        if _SECTION.fullmatch(part.strip()):
            return part.strip(" :\t")
    return None


def cv_page(phrase: str, cv_text: str) -> Optional[int]:
    """Trang (1, 2, ...) chứa lần xuất hiện đầu của `phrase` khi text có ranh giới trang "\f" (PDF nhiều trang); None nếu
    CV một trang / DOCX / không thấy. shortcut: chữ OCR thêm từ ảnh trong PDF (_ocr_missing) nối ở cuối nên tính vào trang
    cuối; cần ghi trang theo từng vùng ảnh nếu muốn đúng hẳn."""
    words = _WORD.findall(phrase or "")
    if "\f" not in (cv_text or "") or not words:
        return None
    m = re.search(r"(?<!\w)" + r"\W+".join(map(re.escape, words)) + r"(?!\w)", cv_text, re.I)
    return cv_text.count("\f", 0, m.start()) + 1 if m else None


def _at(phrase: str, cv_text: str) -> str:
    where = [f"mục {sec}"] if (sec := cv_section(phrase, cv_text)) else []
    where += [f"trang {pg}"] if (pg := cv_page(phrase, cv_text)) else []
    return f" ({', '.join(where)})" if where else ""


def text_evidence(skill: str, cv_text: str, window: int = 5) -> Optional[str]:
    """Đoạn CV chứng minh có `skill` (None nếu không thấy): bằng cấp >= mức yêu cầu; mọi từ nội dung của skill (đã bỏ
    đuôi -ing/-s/-ed...) trong khoảng `window` từ, cùng một mục CV; hoặc một cụm trong nhóm đồng nghĩa (_SYNONYMS).
    Từ ngắn khớp nguyên từ ("Excel" không khớp "excellent"). shortcut: đồng nghĩa ngoài _SYNONYMS ("Content creation" vs
    "wrote press releases") vẫn sót — cần so nghĩa với câu CV (bge-m3) nếu muốn bắt."""
    if not skill or not cv_text:
        return None
    if (_DEG_ANY.search(skill) or _DEG_ABBR.search(skill)) and (need := _degree_level(skill)):
        have = _degree_level(cv_text)
        return f"CV có bằng {_DEG_RANK[have - 1][0]}" if have >= need else None
    if ev := _phrase_in_cv(skill, cv_text, window):
        return ev
    if (ab := _ABBR_BY_FULL.get(_abbr_key(skill))) and (m := re.search(rf"(?<!\w){re.escape(ab)}s?(?!\w)", cv_text)):
        return m.group(0)  # "Accounts payable" ~ CV ghi "AP" (phân biệt hoa thường: không khớp chữ "ap" thường)
    if full := _FULL_BY_ABBR.get(skill.strip().lower()):
        return _phrase_in_cv(full, cv_text, window)
    key = " ".join(skill.lower().split())
    for pat, alts in _SYNONYMS:
        if re.search(pat, key):
            return next((ev for a in alts if (ev := _phrase_in_cv(a, cv_text, window))), None)
    return None


def llm_json(prompt: str, model: str = DEFAULT_MODEL, num_ctx: int = 4096,
             format_schema: Optional[Dict[str, Any]] = None) -> Tuple[Dict, Dict[str, int], float]:
    """Gọi Ollama ở chế độ JSON. Qwen3: tắt "thinking" (nhanh hơn nhiều, bài toán trích xuất không cần)."""
    from parsers.jd_parser import _extract_json

    t0 = time.perf_counter()
    payload = {"model": model, "prompt": prompt, "stream": False, "format": format_schema or "json",
               "options": {"temperature": 0, "num_ctx": num_ctx}}
    if model.startswith("qwen3"):
        payload["think"] = False
    from llm_client import generate  # Ollama hoặc server kiểu OpenAI (vLLM) theo LLM_BACKEND

    body = generate(payload, _TIMEOUT)
    tokens = {"prompt_tokens": int(body.get("prompt_eval_count", 0)), "completion_tokens": int(body.get("eval_count", 0))}
    return _extract_json(body.get("response", "")), tokens, time.perf_counter() - t0


def _load_cache() -> Dict[str, List[str]]:
    global _cache
    if _cache is None:
        _cache = {}
        if JOB_SKILLS_CACHE.exists():
            for line in JOB_SKILLS_CACHE.open(encoding="utf-8"):
                d = json.loads(line)
                _cache[d["key"]] = d["skills"]
    return _cache


def prefetch_job_skills(jobs: List[Dict], model: str = DEFAULT_MODEL) -> int:
    """Nạp kỹ năng đã lưu trong Postgres (cột job_skills, xem db.py) cho cả lô job vào bộ nhớ — MỘT truy vấn.
    DB lỗi / chưa có cột thì bỏ qua (vẫn còn cache jsonl và LLM). Trả số job lấy được từ DB."""
    with _cache_lock:
        cache = _load_cache()
        need = [str(j.get("job_id")) for j in jobs if f"{skills_label(model)}|{j.get('job_id')}" not in cache]
    if not need:
        return 0
    try:
        _ensure_paths()
        from db import fetch_job_skills

        found = fetch_job_skills(need, skills_label(model))
    except Exception:
        return 0
    with _cache_lock:
        for jid, skills in found.items():
            _cache[f"{skills_label(model)}|{jid}"] = skills
    return len(found)


def _persist(job_id: str, skills: List[str], label: str) -> None:
    """Ghi kỹ năng vừa trích (label = skills_label(model)): Postgres (dùng chung mọi máy/lần chạy) + jsonl
    (dự phòng khi không có DB)."""
    try:
        _ensure_paths()
        from db import store_job_skills

        store_job_skills([(job_id, skills)], label)
    except Exception:
        pass
    JOB_SKILLS_CACHE.parent.mkdir(parents=True, exist_ok=True)
    with _file_lock, JOB_SKILLS_CACHE.open("a", encoding="utf-8") as f:  # nhiều luồng trích cùng lúc
        f.write(json.dumps({"key": f"{label}|{job_id}", "skills": skills}, ensure_ascii=False) + "\n")


def cached_job_skills(job: Dict, model: str = DEFAULT_MODEL) -> Tuple[List[str], Dict[str, int], float, bool]:
    """(skills, tokens, giây, hit). Thứ tự tra: bộ nhớ (gồm cả phần prefetch từ DB) -> LLM rồi ghi DB + jsonl."""
    key = f"{skills_label(model)}|{job.get('job_id')}"
    with _cache_lock:
        hit = _load_cache().get(key)
    if hit is not None:
        return hit, {"prompt_tokens": 0, "completion_tokens": 0}, 0.0, True
    skills, tokens, sec = extract_job_skills(job, model)
    with _cache_lock:
        _cache[key] = skills
    _persist(str(job.get("job_id")), skills, skills_label(model))
    return skills, tokens, sec, False


def extract_job_skills(job: Dict, model: str = DEFAULT_MODEL) -> Tuple[List[str], Dict[str, int], float]:
    prompt = _JOB_SKILLS_PROMPT if skills_label(model) == model else _JOB_SKILLS_PROMPT_V2
    out, tokens, sec = llm_json(prompt.format(
        title=job.get("title", ""), description=(job.get("description") or "")[:MAX_JOB_CHARS]), model)
    skills, seen = [], set()
    for s in out.get("required_skills") or []:
        s = str(s).strip(" .;:-")
        if s and len(s) <= 60 and s.lower() not in seen:
            seen.add(s.lower())
            skills.append(s)
    return skills[:12], tokens, sec


def extract_job_requirements(job: Dict, model: str = DEFAULT_MODEL) -> Tuple[Dict, Dict[str, int], float]:
    """Extract structured, JD-grounded skills and hard requirements."""
    out, tokens, sec = llm_json(
        _JOB_REQUIREMENTS_PROMPT_V3.format(
            title=job.get("title", ""), description=(job.get("description") or "")[:MAX_JOB_CHARS]),
        model, num_ctx=4096, format_schema=_JOB_REQUIREMENTS_SCHEMA)
    return _normalize_job_requirements(out, job), tokens, sec


def _normalize_job_requirements(raw: Dict[str, Any], job: Dict) -> Dict[str, Any]:
    jd_text = f"{job.get('title', '')}\n{job.get('description') or ''}"
    generic_aliases = {"management", "sales", "communication", "leadership", "teamwork"}
    skills, seen = [], set()
    for item in raw.get("skills") or []:
        if not isinstance(item, dict):
            continue
        skill = str(item.get("skill") or "").strip(" .;:-")
        if not skill or len(skill) > 60 or _normalize_key(skill) in seen:
            continue
        evidence = _literal_jd_phrase(str(item.get("jd_evidence") or ""), jd_text)
        skill_evidence = _literal_jd_phrase(skill, jd_text)
        if skill_evidence:
            evidence = skill_evidence
        if not evidence or not requirement_evidence_supports(skill, evidence):
            continue
        aliases, alias_seen = [], set()
        raw_aliases = item.get("aliases") or []
        if isinstance(raw_aliases, str):
            raw_aliases = [raw_aliases]
        for alias in raw_aliases:
            if not isinstance(alias, str):
                continue
            alias = alias.strip()
            key = _normalize_key(alias)
            if (not alias or len(alias.split()) < 2 or len(alias.split()) > 5 or key in generic_aliases
                    or key == _normalize_key(skill) or key in alias_seen or not _literal_jd_phrase(alias, jd_text)):
                continue
            aliases.append(alias)
            alias_seen.add(key)
            if len(aliases) == 4:
                break
        requirement_type = item.get("requirement_type")
        if requirement_type not in ("hard", "preferred"):
            requirement_type = "preferred"
        category = item.get("category")
        if category not in ("domain", "tool", "certification", "education", "experience", "compliance"):
            category = "domain"
        skills.append({
            "skill": skill, "jd_evidence": evidence, "aliases": aliases,
            "requirement_type": requirement_type, "category": category,
        })
        seen.add(_normalize_key(skill))

    hard_requirements, hard_seen = [], set()
    valid_types = {"education", "min_years_experience", "domain_experience", "location", "language"}
    for item in raw.get("hard_requirements") or []:
        if not isinstance(item, dict) or item.get("type") not in valid_types:
            continue
        value = str(item.get("value") or "").strip()
        evidence = _literal_jd_phrase(str(item.get("jd_evidence") or ""), jd_text)
        key = (item["type"], _normalize_key(value))
        if not value or not evidence or key in hard_seen:
            continue
        hard_requirements.append({"type": item["type"], "value": value, "jd_evidence": evidence})
        hard_seen.add(key)
        if len(hard_requirements) == 8:
            break
    return {"skills": skills[:10], "hard_requirements": hard_requirements}


def _normalize_key(value: str) -> str:
    return " ".join(value.casefold().split())


def _literal_jd_phrase(phrase: str, jd_text: str) -> Optional[str]:
    words = (phrase or "").split()
    if not words:
        return None
    pattern = r"(?<!\w)" + r"\s+".join(re.escape(word) for word in words) + r"(?!\w)"
    match = re.search(pattern, jd_text or "", flags=re.IGNORECASE)
    return match.group(0) if match else None


def requirement_evidence_supports(label: str, evidence: str) -> bool:
    """Require a meaningful lexical link between an extracted skill and its quoted JD evidence."""
    if _literal_jd_phrase(label, evidence):
        return True
    generic_terms = {"customer", "customers", "client", "clients"}
    label_terms = set(re.findall(r"\w+", _normalize_key(label)))
    evidence_terms = set(re.findall(r"\w+", _normalize_key(evidence)))
    return bool((label_terms & evidence_terms) - generic_terms)


def requirements_label(model: str = DEFAULT_MODEL) -> str:
    return f"{model}@req-v3"


def _load_requirements_cache() -> Dict[str, Dict[str, Any]]:
    global _requirements_cache
    if _requirements_cache is None:
        _requirements_cache = {}
        if JOB_REQUIREMENTS_CACHE.exists():
            with JOB_REQUIREMENTS_CACHE.open(encoding="utf-8") as cache_file:
                for line in cache_file:
                    item = json.loads(line)
                    _requirements_cache[item["key"]] = item["requirements"]
    return _requirements_cache


def cached_job_requirements(job: Dict, model: str = DEFAULT_MODEL) -> Tuple[Dict[str, Any], Dict[str, int], float, bool]:
    key = f"{requirements_label(model)}|{job.get('job_id')}"
    with _cache_lock:
        hit = _load_requirements_cache().get(key)
    if hit is not None:
        return hit, {"prompt_tokens": 0, "completion_tokens": 0}, 0.0, True
    requirements, tokens, sec = extract_job_requirements(job, model)
    with _cache_lock:
        _load_requirements_cache()[key] = requirements
    JOB_REQUIREMENTS_CACHE.parent.mkdir(parents=True, exist_ok=True)
    with _file_lock, JOB_REQUIREMENTS_CACHE.open("a", encoding="utf-8") as cache_file:
        cache_file.write(json.dumps({"key": key, "requirements": requirements}, ensure_ascii=False) + "\n")
    return requirements, tokens, sec, False


def remember_vectors(phrases: List[str], vecs) -> None:
    """Vector cụm đã encode (vd cụm CV encode cùng lời gọi /search) -> SkillMatcher.encode không gọi /embed lại.
    Chỉ bộ nhớ, không ghi skill_phrase_emb (dữ liệu người dùng): mỗi lời gọi /embed trên máy thiếu RAM tốn ~12–15 s."""
    with _vec_lock:
        _vec_cache.update(zip(phrases, vecs))


class SkillMatcher:
    """So kỹ năng job với CV: nguyên văn trong text CV, hoặc gần nghĩa (bge-m3) với một kỹ năng trong CV."""

    def __init__(self, threshold: float = MATCH_THRESHOLD):
        self.threshold = threshold

    def _encode_raw(self, phrases: List[str]) -> np.ndarray:
        _ensure_paths()
        # src/embeddings/embedding.py (bge-m3, dùng chung với search.py; có RETRIEVAL_URL -> service retrieval)
        from embedding import encode_documents

        with _encode_lock:  # 1 lần encode CPU mỗi lúc (các luồng trích kỹ năng gọi warm cùng lúc)
            return np.asarray(encode_documents(phrases), dtype=np.float32)

    def warm(self, phrases: List[str]) -> None:
        """Đưa vector của cụm kỹ năng JOB vào cache (bộ nhớ + Postgres skill_phrase_emb): lấy từ DB, thiếu thì encode
        rồi lưu. Gọi ngay sau khi trích kỹ năng job, trong lúc GPU còn chạy LLM cho job khác -> encode CPU chạy chồng
        lên thời gian chờ LLM. KHÔNG dùng cho cụm của CV (dữ liệu người dùng không lưu vào bảng dùng chung)."""
        with _vec_lock:
            miss = [p for p in dict.fromkeys(phrases) if p not in _vec_cache]
        if not miss:
            return
        try:
            _ensure_paths()
            from db import fetch_phrase_vectors

            found = fetch_phrase_vectors(miss, EMB_LABEL)
        except Exception:
            found = {}
        got = {p: np.frombuffer(b, dtype=np.float32) for p, b in found.items()}
        new = [p for p in miss if p not in got]
        if new:
            vecs = self._encode_raw(new)
            got.update(zip(new, vecs))
            try:
                from db import store_phrase_vectors

                store_phrase_vectors([(p, v.tobytes()) for p, v in zip(new, vecs)], EMB_LABEL)
            except Exception:
                pass
        with _vec_lock:
            if len(_vec_cache) > MAX_VEC_CACHE:  # server chạy lâu: giới hạn ~80 MB, phần còn lại vẫn ở Postgres
                _vec_cache.clear()
            _vec_cache.update(got)

    def encode(self, phrases: List[str]) -> np.ndarray:
        """Vector chuẩn hoá; cụm đã có trong cache (warm) không encode lại."""
        if not phrases:
            return np.zeros((0, 1), dtype=np.float32)
        with _vec_lock:
            known = {p: _vec_cache[p] for p in phrases if p in _vec_cache}
        rest = list(dict.fromkeys(p for p in phrases if p not in known))
        if rest:
            vecs = self._encode_raw(rest)
            known.update(zip(rest, vecs))
            remember_vectors(rest, vecs)  # career_advice dùng lại cụm CV mà rank_jobs vừa encode
        return np.stack([known[p] for p in phrases])

    def match(self, job_skills: List[str], cv_skills: List[str], cv_text: str,
              emb: Optional[Dict[str, np.ndarray]] = None,
              skill_specs: Optional[List[Dict[str, Any]]] = None) -> Dict:
        """{'matched': [(job_skill, bằng_chứng)], 'missing': [job_skill], 'text_only': [job_skill khớp chỉ nhờ text_evidence]}.
        cv_skills nên gồm cả chức danh và học vấn của CV (xem cv_phrases) để "Bachelor degree" không bị báo thiếu."""
        if skill_specs is not None:
            job_skills = [str(item.get("skill") or "") for item in skill_specs]
        matched, missing, text_only = [], [], []
        if emb is not None:  # embedding đã tính sẵn theo lô (explain_jobs)
            J = np.stack([emb[s] for s in job_skills]) if job_skills else np.zeros((0, 1), dtype=np.float32)
            C = np.stack([emb[s] for s in cv_skills]) if cv_skills else np.zeros((0, 1), dtype=np.float32)
        else:
            J, C = self.encode(job_skills), self.encode(cv_skills)
        sims = J @ C.T if len(cv_skills) and len(job_skills) else np.zeros((len(job_skills), 0))
        for i, s in enumerate(job_skills):
            if _has(s, cv_text):
                matched.append((s, f"nguyên văn trong CV{_at(s, cv_text)}"))
            elif (sims.shape[1] and sims[i].max() >= self.threshold
                  and _has_specific_evidence(cv_skills[int(sims[i].argmax())])):
                ev = text_evidence(s, cv_text)  # có cả chữ trong CV: nêu chữ đó thay vì cụm gần nghĩa
                matched.append((s, f"CV ghi{_at(ev, cv_text)}: {ev}") if ev
                               else (s, f"≈ {cv_skills[int(sims[i].argmax())]} ({sims[i].max():.2f})"))
            elif ev := text_evidence(s, cv_text):  # sau cosine: text_only = đúng phần xếp hạng cũ tính là thiếu
                matched.append((s, f"CV ghi{_at(ev, cv_text)}: {ev}"))
                text_only.append(s)
            else:
                missing.append(s)
        return {"matched": matched, "missing": missing, "text_only": text_only}


# Mục LLM hay trích từ JD nhưng KHÔNG phải kỹ năng: yêu cầu số năm (đã có yếu tố cấp độ riêng) và phẩm chất chung
# chung (không kiểm được từ CV). Bằng cấp / chứng chỉ / giấy phép vẫn GIỮ — đó là yêu cầu thật.
_NON_SKILL_RE = re.compile(
    r"\b\d+\s*\+?\s*(?:years?|yrs?|months?|năm|tháng)\b|^(?:experience|kinh nghiệm)$|work ethic|attention to detail|self[- ]?(?:starter|motivat|"
    r"initiative|driven)|team player|positive attitude|reliab|dependab|punctual|flexible schedule|flexibility|"
    r"physical stamina|stamina|ability to (?:lift|stand|work)|lifting|grooming|uniform|professional appearance|"
    r"adaptab|fast[- ]paced|willingness|eagerness|passion|enthusias|"
    # thêm 2026-10-12 (gợi ý phát triển nghề): điều kiện làm việc / thái độ, không phải thứ học được
    r"schedules?\b|weekends?|holidays|may be required|\benvironment$|attitude|authenticity|"
    r"professionalism|discretion|integrity|honesty|punctuality|oriented$|"
    # thêm 2026-10-14: yêu cầu bằng cấp (tư vấn từng khuyên "phát triển kỹ năng Cao đẳng")
    r"^(?:trung cấp|cao đẳng|đại học|tốt nghiệp|bằng (?:cấp|cử nhân|đại học|cao đẳng))|"
    r"^(?:bachelor|master|associate|high school|ph\.?d|doctorate)\b|\bdegree$|\bdiploma$", re.IGNORECASE)


# Đuôi chung "Data analysis skills", "Accounting experience" (prompt v2 sinh ~1/3 mục như vậy) làm hỏng khớp nguyên văn
# với CV: bỏ đi thì top-5 cuối P@5 0,90 -> 0,92, nDCG@5 0,596 -> 0,654 (20 CV, nhãn fit thật).
_SUFFIX_RE = re.compile(r"\s+(?:skills?|experience|knowledge|proficiency|abilit(?:y|ies))$", re.IGNORECASE)


# Phúc lợi / mô tả công ty LLM chép nhầm vào "yêu cầu" (40 JD gold, 2026-10-15: "PTO", "Stable company", "Work-life
# balance"...). Khớp NGUYÊN mục: "Benefits administration", "Health insurance billing", "401(k) administration" là kỹ năng thật.
_BENEFIT_RE = re.compile(
    r"^(?:pto|paid time off|paid (?:vacation|holidays?|leave|sick leave)|401\s*\(?k\)?(?: match(?:ing)?)?|"
    r"(?:health|dental|vision|life|medical) insurance|(?:employee )?benefits(?: package)?|pension plan|"
    r"(?:supplemental |\w+ )?retirement(?: plan)?|stock options?|work\s*[-/&]?\s*(?:and )?life balance|"
    r"stable company|(?:startup|collaborative|inclusive|supportive|dynamic|friendly) (?:environment|culture)|"
    r"diverse team|high[- ]growth (?:organization|company)|equal opportunity employer|"
    r"relocation (?:assistance|program|package)|remote work(?: option)?|hybrid work(?:ing)?|"
    r"flexible (?:hours|schedule|scheduling|work schedule|working hours)|(?:employee|staff|tee time) discounts?|"
    r"(?:vehicle )?parking allowance|(?:professional|career) (?:growth|development|advancement)(?: opportunities)?|"
    r"professionalgrowth|(?:competitive )?(?:salary|pay|wages?)|(?:performance |annual )?bonus(?:es)?|"
    r"13th[- ]month (?:salary|bonus)|lương.*|thưởng.*|bảo hiểm.*|phúc lợi.*|bhxh.*|bhyt.*|bhtn.*|xe đưa đón.*|"
    r"(?:full|part)[- ]time(?: availability| position| work)?)$", re.IGNORECASE)


def normalize_skills(skills: List[str]) -> List[str]:
    """Bỏ đuôi chung (xem _SUFFIX_RE), mục phúc lợi (_BENEFIT_RE) và trùng lặp sau khi bỏ."""
    out = (_SUFFIX_RE.sub("", s).strip() or s for s in skills)
    return list(dict.fromkeys(s for s in out if not _BENEFIT_RE.match(s.strip())))


# Kỹ năng mềm chung chung (khớp NGUYÊN mục, sau normalize_skills bỏ đuôi "skills"): job nào cũng ghi, không kiểm được từ
# CV, báo "thiếu" chỉ gây nhiễu. Top mục trong job_skills (2026-10-15): Team collaboration 81, Problem solving 52, Time
# management 47, Communication 45... Giữ mục gắn nghề: Team leadership, Client communication, Negotiation.
_SOFT_RE = re.compile(
    r"^(?:(?:strong|excellent|good|effective|clear|kỹ năng)\s+)*"
    r"(?:(?:written|verbal|oral|interpersonal)(?:\s*(?:and|&|/)\s*(?:written|verbal|oral))?\s+)?"
    r"(?:communications?|interpersonal|verbal|written|oral|team\s*work|teamwork|team collaboration|collaboration|cross-functional collaboration|"
    r"problem[- ]?solving|critical thinking|analytical(?: thinking)?|strategic thinking|logical thinking|"
    r"time management|organi[sz]ational|organi[sz]ation|multi[- ]?tasking|independent work|working independently|"
    r"relationship building|technical expertise|industry trends|confidentiality|"
    r"giao tiếp|làm việc nhóm|giải quyết vấn đề|quản lý thời gian|tư duy (?:logic|phân tích)|"
    r"chịu được áp lực(?: công việc)?|ham học hỏi|cẩn thận|trung thực|chủ động)$", re.IGNORECASE)


def filter_requirements(skills: List[str]) -> List[str]:
    """Bỏ mục không phải kỹ năng (_NON_SKILL_RE) và kỹ năng mềm chung chung (_SOFT_RE) khỏi danh sách yêu cầu của job."""
    return [s for s in skills if not _NON_SKILL_RE.search(s) and not _SOFT_RE.match(s.strip())]


def rank_missing(missing: List[str], job: Dict) -> List[str]:
    """Mục thiếu quan trọng trước: có trong tiêu đề job (+4, luôn hơn mô tả), số lần nhắc trong mô tả (tối đa +3). Cùng điểm giữ thứ
    tự LLM trả (prompt yêu cầu "most important first")."""
    title, desc = job.get("title") or "", job.get("description") or ""

    def score(s: str) -> int:
        return 4 * _has(s, title) + min(3, len(re.findall(rf"(?<!\w){re.escape(s)}(?!\w)", desc, re.IGNORECASE)))

    return sorted(missing, key=lambda s: -score(s))


def cv_phrases(cv: Dict) -> List[str]:
    """Các cụm đại diện CV để so nghĩa: kỹ năng + chức danh + học vấn."""
    out = [str(s) for s in cv.get("skills") or [] if str(s).strip()]
    out += [str(cv[k]) for k in ("title", "education") if str(cv.get(k) or "").strip()]
    return out


def _rank_cov(m: Dict, skill_specs: Optional[List[Dict[str, Any]]] = None) -> float:
    """Độ phủ ranking: legacy giữ điểm cũ; V3 cho match chữ/alias đủ điểm và match ngữ nghĩa nửa điểm."""
    if skill_specs is not None:
        evidence = dict(m["matched"])
        total = len(skill_specs)
        if not total:
            return 0.5
        score = sum(
            _STRUCTURED_SEMANTIC_WEIGHT if str(evidence[item["skill"]]).startswith("≈") else _STRUCTURED_EXACT_WEIGHT
            for item in skill_specs if item["skill"] in evidence
        )
        return score / total
    n_ok = len(m["matched"]) - len(m["text_only"])
    n = len(m["matched"]) + len(m["missing"])
    return n_ok / n if n else 0.5


def template_reason(job: Dict, cv: Dict, matched: List[str], missing: List[str]) -> str:
    n = len(matched) + len(missing)
    parts = [f"Đáp ứng {len(matched)}/{n} yêu cầu của job" + (f" ({', '.join(matched)})." if matched else ".")]
    if missing:
        parts.append(f"Chưa thấy trong CV: {', '.join(missing)}.")
    if job.get("experience"):
        parts.append(f"Cấp độ job: {job['experience']}; CV: {cv.get('years_experience') or '?'} năm kinh nghiệm.")
    return " ".join(parts)


def explain_job(job: Dict, cv: Dict, cv_text: str, matcher: SkillMatcher, model: str = DEFAULT_MODEL,
                verbalize: bool = False, use_cache: bool = True, job_skills: Optional[List[str]] = None,
                emb: Optional[Dict[str, np.ndarray]] = None,
                skill_specs: Optional[List[Dict[str, Any]]] = None) -> Dict:
    """Giải thích 1 job. Lỗi LLM ở bước nào thì bước đó rơi về cách đơn giản (ghi trong 'method')."""
    tokens = {"prompt_tokens": 0, "completion_tokens": 0}
    t0 = time.perf_counter()
    method = "llm"
    if skill_specs is None:
        job_skills = normalize_skills(job_skills) if job_skills is not None else None
    elif job_skills is None:
        job_skills = [str(item.get("skill") or "") for item in skill_specs]
    if job_skills is None:
        try:
            if use_cache:
                job_skills, t, _, _ = cached_job_skills(job, model)
            else:
                job_skills, t, _ = extract_job_skills(job, model)
            for k in tokens:
                tokens[k] += t[k]
        except Exception as e:
            print(f"[explain] trích kỹ năng job {job.get('job_id')} lỗi ({type(e).__name__}: {e})")
            job_skills, method = [], "fallback"
    if skill_specs is None:
        job_skills = normalize_skills(job_skills)
        m = matcher.match(job_skills, cv_phrases(cv), cv_text, emb)
    else:
        m = matcher.match(job_skills, cv_phrases(cv), cv_text, emb, skill_specs=skill_specs)
    matched = [s for s, _ in m["matched"]]
    # Mục chỉ khớp nhờ so nghĩa ("≈ cụm của CV") mà toàn văn CV không có chữ nào của nó: mức "gần giống", phần HIỂN THỊ không
    # gọi là đã có (đo 2026-11-10: tới 10/60 kỹ năng cùng nghề khớp nhầm kiểu "Payroll processing" ≈ "Invoice processing").
    # matched_skills / match_evidence / skill_cov giữ nguyên: xếp hạng và các bộ eval đã đo với chúng.
    similar = [[s, ev[2:].rsplit(" (", 1)[0]] for s, ev in m["matched"] if ev.startswith("≈") and not text_evidence(s, cv_text)]
    # Hiển thị: bỏ mục không phải kỹ năng ("5 years experience", "work ethic"). Xếp hạng (rank_jobs) vẫn dùng
    # danh sách đầy đủ "missing_all" — đúng cấu hình đã đo trên nhãn fit (bộ lọc không cải thiện xếp hạng).
    missing = rank_missing(filter_requirements(m["missing"]), job)
    reason = template_reason(job, cv, matched, missing)
    if verbalize and job_skills:
        try:
            out, t, _ = llm_json(_VERBALIZE_PROMPT.format(
                title=job.get("title", ""), experience=job.get("experience") or "không rõ cấp độ",
                cv_title=cv.get("title", ""), years=cv.get("years_experience") or "?",
                matched=", ".join(matched) or "không có", missing=", ".join(missing) or "không có"), model)
            for k in tokens:
                tokens[k] += t[k]
            if str(out.get("summary") or "").strip():
                reason = str(out["summary"]).strip()
        except Exception as e:
            print(f"[explain] diễn đạt lý do lỗi ({type(e).__name__}: {e}) — dùng câu mẫu")
    return {"job_skills": job_skills, "matched_skills": matched, "similar_skills": similar, "match_evidence": m["matched"],
            "missing_skills": missing, "missing_all": m["missing"], "skill_cov": _rank_cov(m, skill_specs), "reason": reason, "tokens": tokens, "method": method,
            "latency_s": time.perf_counter() - t0}


def explain_jobs(jobs: List[Dict], cv: Dict, cv_text: str, model: Optional[str] = None,
                 verbalize: Optional[bool] = None) -> List[Dict]:
    """verbalize mặc định theo env; requirements V3 bật riêng bằng CV2JOB_REQUIREMENTS_V3=1."""
    if verbalize is None:
        verbalize = os.getenv("CV2JOB_VERBALIZE", "0") == "1"
    model = model or DEFAULT_MODEL
    matcher = SkillMatcher()
    requirements_v3 = os.getenv("CV2JOB_REQUIREMENTS_V3", "0") == "1"
    if not requirements_v3:
        prefetch_job_skills(jobs, model)  # 1 truy vấn DB cho cả lô; job chưa có mới gọi LLM
    # 1) kỹ năng từng job (cache / LLM, LLM_PARALLEL luồng) + vector cụm kỹ năng job (cache / encode)
    # 2) encode cụm của CV (cụm job đã có vector)  3) so khớp từng job

    def one(j):
        if requirements_v3:
            try:
                requirements, t, _, _ = cached_job_requirements(j, model)
                specs = requirements["skills"]
                j["skill_specs"] = specs
                j["hard_requirements"] = requirements["hard_requirements"]
                skills = [item["skill"] for item in specs]
                phrases = skills + [alias for item in specs for alias in item["aliases"]]
                try:
                    matcher.warm(phrases)
                except Exception as e:
                    print(f"[explain] encode yêu cầu job {j.get('job_id')} lỗi ({type(e).__name__}: {e})")
                return skills, t, "llm", specs, phrases
            except Exception as e:
                print(f"[explain] trích yêu cầu job {j.get('job_id')} lỗi ({type(e).__name__}: {e})")
                j["skill_specs"], j["hard_requirements"] = [], []
                return [], {"prompt_tokens": 0, "completion_tokens": 0}, "fallback", [], []
        try:
            sk, t, _, _ = cached_job_skills(j, model)
        except Exception as e:
            print(f"[explain] trích kỹ năng job {j.get('job_id')} lỗi ({type(e).__name__}: {e})")
            return [], {"prompt_tokens": 0, "completion_tokens": 0}, "fallback", None, []
        try:
            matcher.warm(normalize_skills(sk))  # encode CPU chồng lên lúc các luồng khác chờ LLM
        except Exception as e:
            print(f"[explain] encode kỹ năng job {j.get('job_id')} lỗi ({type(e).__name__}: {e})")
        return sk, t, "llm", None, normalize_skills(sk)

    if LLM_PARALLEL > 1 and len(jobs) > 1:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(min(LLM_PARALLEL, len(jobs))) as ex:
            res = list(ex.map(one, jobs))
    else:
        res = [one(j) for j in jobs]
    pre, toks, methods, specs, job_phrases = (list(x) for x in zip(*res)) if res else ([], [], [], [], [])
    phrases = list(dict.fromkeys(cv_phrases(cv) + [phrase for row in job_phrases for phrase in row]))
    emb = dict(zip(phrases, matcher.encode(phrases)))
    out = []
    for j, sk, t, mth, skill_specs in zip(jobs, pre, toks, methods, specs):
        r = explain_job(j, cv, cv_text, matcher, model, verbalize, job_skills=sk, emb=emb, skill_specs=skill_specs)
        r["tokens"] = {k: r["tokens"][k] + t[k] for k in t}
        r["method"] = mth
        out.append(r)
    return out
