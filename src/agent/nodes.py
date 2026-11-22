"""
nodes.py
---------
Các node của LangGraph Agent (JD -> CV), luồng chạy thật end-to-end:

  1. jd_parsing_node          → src/parsers/jd_parser.py (Local LLM + fallback rule-based)
  2. candidate_retrieval_node → src/embeddings/cv_search.py: tìm CV thật trong Resume.csv
                                (bge-m3 + hybrid BM25, cấu hình đã chốt ở Eval/results/vector_db_best_config.json)
  3. cv_integrity_node        → src/security/cv_guard.py (gắn cờ chữ ẩn / prompt injection / nhồi keyword)
  4. reranking_node           → xếp theo điểm hybrid, hạ CV bị cv_guard gắn cờ nặng.
                                KHÔNG dùng cross-encoder: đã thử bge-reranker-v2-m3, kết quả kém hơn
                                (xem vault 03-Data-Pipeline/Vector-DB-tuning-va-danh-gia.md mục 5).
  5. explainable_reasoning_node → giải thích theo kỹ năng: đối chiếu required_skills của JD với nội dung CV.
                                Chưa gọi LLM (xem TODO cuối file).
  6. db_logging_node          → INSERT thật vào bảng agent_runs (Postgres); DB không kết nối được thì ghi
                                logs/agent_runs.jsonl để không mất vết.

Không còn dữ liệu mock: node nào lỗi sẽ trả kết quả rỗng và ghi rõ lý do vào execution_logs.
"""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from agent.state import AgentState

# search/cv_search/jd_parser coi src/embeddings/ và src/parsers/ là root khi import
# ("from config import settings"...), còn file này chạy với src/ là root.
_SRC_DIR = Path(__file__).resolve().parent.parent
for _p in (_SRC_DIR, _SRC_DIR / "parsers", _SRC_DIR / "embeddings"):  # embeddings đứng đầu: "db" phải là embeddings/db.py, không phải thư mục src/db/
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

try:
    from jd_parser import parse_jd as _parse_jd_impl
except Exception as e:  # pragma: no cover
    _parse_jd_impl = None
    print(f"[nodes] Không import được jd_parser.py: {e}")

from security.cv_guard import cv_integrity_node  # noqa: E402,F401  (đăng ký làm node trong workflow.py)

DEFAULT_TOP_K = 5
_LOG_DIR = _SRC_DIR.parent / "logs"
# Mức cv_guard bị đẩy xuống cuối danh sách (giữ trong báo cáo để người duyệt thấy, không loại hẳn).
_DEMOTE_LEVELS = {"high", "critical"}


def _log(state: AgentState, msg: str) -> List[str]:
    return (state.get("execution_logs") or []) + [msg]


# --------------------------------------------------------------------------
# Node 1: JD parsing
# --------------------------------------------------------------------------
def jd_parsing_node(state: AgentState) -> Dict:
    """Phân tích JD thành JSON {required_skills, min_experience, education}."""
    print("[Agent Node 1] Parsing Job Description...")
    if _parse_jd_impl is None:
        return {"parsed_jd": {"required_skills": [], "min_experience": 0, "education": "Not specified"},
                "execution_logs": _log(state, "jd_parser.py không import được — parsed_jd rỗng")}
    from parsers.jd_schema import validate_jd_fields

    jd, issues = validate_jd_fields(_parse_jd_impl(state["raw_jd_text"]))  # jd_parser đã chuẩn hoá; ở đây lấy thêm issues để log
    return {"parsed_jd": jd, "jd_issues": issues,
            "execution_logs": _log(state, "Parsed JD via jd_parser.py (LLM/fallback)" + (f"; JD: {', '.join(issues)}" if issues else ""))}


# --------------------------------------------------------------------------
# Node 2: Candidate retrieval (CV thật)
# --------------------------------------------------------------------------
# Giới hạn độ dài raw JD (ký tự) trước khi encode: bge-m3 trong cv_search cắt ở 512 token,
# cắt sớm theo ranh giới từ để tránh tokenize JD cực dài một cách vô ích.
_MAX_JD_CHARS_FOR_EMBEDDING = 4000


def _truncate_for_embedding(text: str, max_chars: int = _MAX_JD_CHARS_FOR_EMBEDDING) -> str:
    text = text.strip()
    if len(text) <= max_chars:
        return text
    truncated = text[:max_chars]
    last_space = truncated.rfind(" ")
    return (truncated[:last_space] if last_space > 0 else truncated).strip()


def _build_query_from_parsed_jd(parsed_jd: Dict[str, Any], raw_jd_text: str = "") -> str:
    """Dùng RAW JD làm query (parsed_jd do LLM tóm tắt quá gọn làm semantic search lạc hướng —
    debug_search.py đã chứng minh). Chỉ khi không có raw JD mới ghép tạm từ parsed_jd."""
    raw_jd_text = (raw_jd_text or "").strip()
    if raw_jd_text:
        return _truncate_for_embedding(raw_jd_text)
    parts = []
    if parsed_jd.get("required_skills"):
        parts.append(", ".join(parsed_jd["required_skills"]))
    if parsed_jd.get("education") not in (None, "", "Not specified"):
        parts.append(f"{parsed_jd['education']} degree")
    if parsed_jd.get("min_experience"):
        parts.append(f"{parsed_jd['min_experience']} years experience")
    return " ".join(parts)


def candidate_retrieval_node(state: AgentState) -> Dict:
    """Top-K CV cho JD qua cv_search.search_cvs(). k lấy từ state['top_k'] (mặc định 5).
    Text CV được đưa vào state['cv_texts'] để cv_guard và node giải thích dùng."""
    print("[Agent Node 2] Retrieving candidate CVs...")
    k = int(state.get("top_k") or DEFAULT_TOP_K)
    query = _build_query_from_parsed_jd(state.get("parsed_jd") or {}, state.get("raw_jd_text", ""))
    if not query:
        return {"retrieved_candidates": [], "cv_texts": {},
                "execution_logs": _log(state, "JD rỗng — bỏ qua truy xuất")}
    try:
        from cv_search import search_cvs

        hits = search_cvs(query, k=k)
    except Exception as e:
        print(f"[Agent Node 2] cv_search lỗi: {e}")
        return {"retrieved_candidates": [], "cv_texts": {},
                "execution_logs": _log(state, f"cv_search lỗi: {type(e).__name__}: {e}")}

    candidates = [{"id": h["cv_id"], "name": f"CV {h['cv_id']}", "category": h["category"],
                   "retrieval_score": h["score"], "dense_score": h["dense_score"]} for h in hits]
    return {"retrieved_candidates": candidates,
            "cv_texts": {h["cv_id"]: h["text"] for h in hits},
            "execution_logs": _log(state, f"Retrieved {len(candidates)} CV via cv_search (bge-m3 + BM25 hybrid)")}


# --------------------------------------------------------------------------
# Node 4: Ranking (sau cv_guard)
# --------------------------------------------------------------------------
def reranking_node(state: AgentState) -> Dict:
    """Giữ thứ tự hybrid, nhưng CV bị cv_guard đánh giá high/critical bị đẩy xuống cuối."""
    print("[Agent Node 4] Ranking candidates (hybrid score + cv_guard)...")
    integrity = state.get("cv_integrity") or {}
    ranked = []
    for c in state.get("retrieved_candidates") or []:
        rep = integrity.get(c["id"], {})
        ranked.append({**c, "integrity_level": rep.get("level", "unchecked"),
                       "integrity_action": rep.get("action", "score_normally")})
    ranked.sort(key=lambda c: (c["integrity_level"] in _DEMOTE_LEVELS, -c["retrieval_score"]))
    demoted = sum(c["integrity_level"] in _DEMOTE_LEVELS for c in ranked)
    return {"reranked_candidates": ranked,
            "execution_logs": _log(state, f"Ranked {len(ranked)} CV by hybrid score; {demoted} demoted by cv_guard")}


# --------------------------------------------------------------------------
# Node 5: Giải thích
# --------------------------------------------------------------------------
# Từ không mang nội dung kỹ năng — LLM hay trả cả cụm như "2+ years of acute care experience".
_SKILL_FILLER = {"and", "or", "of", "the", "for", "with", "in", "on", "to", "a", "an", "year", "years",
                 "experience", "experienced", "required", "preferred", "strong", "knowledge", "ability", "skills"}


def _skill_in_text(skill: str, text: str) -> bool:
    """Khớp nguyên cụm; nếu không, khớp khi MỌI từ nội dung của cụm đều xuất hiện trong CV."""
    def has(term: str) -> bool:
        return re.search(rf"(?<!\w){re.escape(term)}(?!\w)", text, flags=re.IGNORECASE) is not None

    if has(skill):
        return True
    words = [w for w in re.findall(r"[^\W_]+(?:[+#]+)?", skill.lower()) if w not in _SKILL_FILLER and not w.isdigit()]
    return bool(words) and all(has(w) for w in words)


def explainable_reasoning_node(state: AgentState) -> Dict:
    """Lý do xếp hạng dựa trên bằng chứng: kỹ năng JD yêu cầu có/không xuất hiện trong CV
    (dùng text đã lọc chữ ẩn của cv_guard nếu có), cộng ngành và cảnh báo cv_guard."""
    print("[Agent Node 5] Generating explanations...")
    skills = (state.get("parsed_jd") or {}).get("required_skills") or []
    clean = state.get("cv_clean_texts") or {}
    raw = state.get("cv_texts") or {}

    report = []
    for c in state.get("reranked_candidates") or []:
        text = (clean.get(c["id"]) or {}).get("text") or raw.get(c["id"], "")
        matched = [s for s in skills if _skill_in_text(s, text)]
        missing = [s for s in skills if s not in matched]
        parts = [f"Ngành CV: {c['category']}.", f"Điểm hybrid {c['retrieval_score']:.3f} (cosine {c['dense_score']:.3f})."]
        if skills:
            parts.append(f"Khớp {len(matched)}/{len(skills)} kỹ năng JD"
                         + (f": {', '.join(matched)}." if matched else ".")
                         + (f" Thiếu: {', '.join(missing)}." if missing else ""))
        else:
            parts.append("JD không trích được kỹ năng cụ thể — xếp hạng chỉ theo độ tương đồng nội dung.")
        if c["integrity_level"] not in ("clean", "unchecked"):
            parts.append(f"CẢNH BÁO cv_guard: {c['integrity_level']} ({c['integrity_action']}).")
        report.append({"id": c["id"], "name": c["name"], "category": c["category"],
                       "score": round(c["retrieval_score"], 4), "matched_skills": matched,
                       "missing_skills": missing, "integrity_level": c["integrity_level"],
                       "reason": " ".join(parts)})
    return {"final_ranking_report": report,
            # Node này không gọi LLM; jd_parser chưa trả số token nên chưa đo được phần LLM của Node 1.
            "token_usage": {"prompt_tokens": 0, "completion_tokens": 0},
            "execution_logs": _log(state, f"Explained {len(report)} CV (skill-evidence, no LLM)")}


# --------------------------------------------------------------------------
# Node 6: Ghi log
# --------------------------------------------------------------------------
_CREATE_AGENT_RUNS = """
CREATE TABLE IF NOT EXISTS agent_runs (
    run_id          SERIAL PRIMARY KEY,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    raw_jd_text     TEXT,
    parsed_jd       JSONB,
    final_report    JSONB,
    cv_integrity    JSONB,
    token_usage     JSONB,
    execution_logs  JSONB
);
ALTER TABLE agent_runs ADD COLUMN IF NOT EXISTS mode TEXT;        -- jd_to_cv | cv_to_job
ALTER TABLE agent_runs ADD COLUMN IF NOT EXISTS parsed_cv JSONB;
"""


def _run_record(state: AgentState, logs: List[str]) -> Dict[str, Any]:
    return {"mode": state.get("mode", "jd_to_cv"), "parsed_cv": state.get("parsed_cv") or {},
            "raw_jd_text": state.get("raw_jd_text", ""), "parsed_jd": state.get("parsed_jd") or {},
            "final_report": state.get("final_ranking_report") or [],
            "cv_integrity": state.get("cv_integrity") or {}, "token_usage": state.get("token_usage") or {},
            "execution_logs": logs}


def _insert_run(rec: Dict[str, Any]) -> int:
    from psycopg2.extras import Json

    from db import get_db_connection

    conn = get_db_connection()
    if conn is None:
        raise ConnectionError("get_db_connection() trả None")
    try:
        with conn, conn.cursor() as cur:
            cur.execute(_CREATE_AGENT_RUNS)
            cur.execute(
                "INSERT INTO agent_runs (mode, parsed_cv, raw_jd_text, parsed_jd, final_report, cv_integrity, "
                "token_usage, execution_logs) VALUES (%s, %s, %s, %s, %s, %s, %s, %s) RETURNING run_id;",
                (rec["mode"], Json(rec["parsed_cv"]), rec["raw_jd_text"], Json(rec["parsed_jd"]), Json(rec["final_report"]),
                 Json(rec["cv_integrity"]), Json(rec["token_usage"]), Json(rec["execution_logs"])))
            return cur.fetchone()[0]
    finally:
        conn.close()


def db_logging_node(state: AgentState) -> Dict:
    """Lưu đầu vào (JD hoặc CV đã parse), kết quả, cv_guard, token và log vào Postgres (bảng agent_runs,
    tự tạo/thêm cột nếu chưa có). Dùng cho cả 2 chế độ jd_to_cv và cv_to_job.
    Lỗi DB -> ghi logs/agent_runs.jsonl. state['persist'] = False để bỏ qua (vd khi eval hàng loạt)."""
    print("[Agent Node 6] Saving run...")
    if state.get("persist") is False:
        return {"execution_logs": _log(state, "persist=False — không ghi log run")}
    rec = _run_record(state, _log(state, "db_logging_node"))
    try:
        run_id = _insert_run(rec)
        msg = f"Saved run to Postgres agent_runs (run_id={run_id})"
    except Exception as e:
        _LOG_DIR.mkdir(parents=True, exist_ok=True)
        path = _LOG_DIR / "agent_runs.jsonl"
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"created_at": datetime.now(timezone.utc).isoformat(), **rec},
                               ensure_ascii=False, default=str) + "\n")
        msg = f"Postgres lỗi ({type(e).__name__}: {e}) — đã ghi {path.name}"
    return {"execution_logs": _log(state, msg)}


# ---------------------------------------------------------------------------
# TODO:
#   1. explainable_reasoning_node: gọi Local LLM (Ollama) để viết lý do, đưa CV qua
#      cv_guard.wrap_untrusted() + UNTRUSTED_NOTICE để chống prompt injection; ghi token thật.
#   2. jd_parser trả về số token để token_usage phản ánh cả Node 1.
#   3. CV upload (PDF/DOCX): cv_parser.py + đưa vào index của cv_search (hiện chỉ có Resume.csv).
#   4. Khi corpus CV lớn: chuyển cv_search sang Qdrant (HNSW m=16, ef_construct=128, hnsw_ef=100).
# ---------------------------------------------------------------------------
