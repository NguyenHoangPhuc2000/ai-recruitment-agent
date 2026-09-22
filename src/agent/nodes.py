"""
nodes.py — BASELINE #2
------------------------
Thay thế mock trong 2/5 node của LangGraph Agent bằng code thật, theo
đúng kế hoạch trong vault (00-Overview/MOC-Lien-ket-Module.md, mục
"Các điểm đứt gãy"):

  1. jd_parsing_node   → gọi src/parsers/jd_parser.py (baseline #1)
  2. candidate_retrieval_node → gọi src/embeddings/search.py::weighted_hybrid_search_top_k()

3 node còn lại (reranking_node, explainable_reasoning_node, db_logging_node)
VẪN GIỮ MOCK — nằm ngoài phạm vi 2 baseline này, xem TODO ở cuối file.

--- GIỚI HẠN QUAN TRỌNG CẦN BIẾT KHI ĐỌC BASELINE NÀY ---
Vault đã ghi rõ: hệ thống hiện có 2 vector store SONG SONG, KHÔNG LIÊN
THÔNG —
  - job_postings (PostgreSQL + pgvector, src/embeddings/) chứa TIN TUYỂN
    DỤNG (job), có search.py sẵn sàng dùng được.
  - resume_corpus_cv (Qdrant, Database/) chứa CV THẬT, nhưng KHÔNG có
    hàm search nào đọc từ đây, và cv_parser.py vẫn trống 100%.

Vì vậy, candidate_retrieval_node baseline này BẮT BUỘC phải gọi vào
job_postings (nguồn dữ liệu thật DUY NHẤT có sẵn hàm search) — nó KHÔNG
trả về CV ứng viên thật, mà trả về danh sách JOB POSTING liên quan nhất
tới JD đầu vào, được ánh xạ tạm sang shape `Candidate` để pipeline sau
(rerank/explain) không bị vỡ.

Đây LÀ MỘT GIỚI HẠN CÓ CHỦ Ý của baseline, không phải lỗi — nó phơi bày
đúng lỗ hổng kiến trúc thật của dự án (điểm đứt gãy #3 và #4 trong vault)
thay vì che giấu bằng mock. Việc nối vào Qdrant/resume_corpus_cv cần:
  a) cv_parser.py được implement (Khánh)
  b) một hàm search cho Qdrant tương đương search.py (chưa tồn tại)
→ để lại cho baseline tiếp theo, xem TODO cuối file.
"""

from __future__ import annotations

import os
import sys
from typing import Any, Dict, List

from agent.state import AgentState

# ---------------------------------------------------------------------------
# Xử lý import path: search.py/config.py nằm trong src/embeddings/ và tự
# import lẫn nhau bằng "from config import settings" / "from db import
# get_db_connection" (tức là coi src/embeddings/ là root), trong khi
# nodes.py này được chạy với src/ là root (import "agent.state").
# Thêm src/embeddings/ và src/parsers/ vào sys.path để cả 2 kiểu import
# cùng hoạt động mà KHÔNG cần sửa lại search.py/config.py/jd_parser.py.
# ---------------------------------------------------------------------------
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))  # src/agent/
_SRC_DIR = os.path.dirname(_THIS_DIR)  # src/
_EMBEDDINGS_DIR = os.path.join(_SRC_DIR, "embeddings")
_PARSERS_DIR = os.path.join(_SRC_DIR, "parsers")

for _p in (_EMBEDDINGS_DIR, _PARSERS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from jd_parser import parse_jd as _parse_jd_impl
except Exception as e:  # pragma: no cover
    _parse_jd_impl = None
    print(f"[nodes] Không import được jd_parser.py: {e}")

try:
    from search import weighted_hybrid_search_top_k as _search_impl
except Exception as e:  # pragma: no cover
    _search_impl = None
    print(f"[nodes] Không import được search.py: {e}")


# API endpoint đến Local LLM (Chạy Qwen2.5 / Llama 3.1 via Ollama/vLLM)
LOCAL_LLM_URL = "http://localhost:11434/api/generate"


def jd_parsing_node(state: AgentState) -> Dict:
    """Node 1: Phân tích JD thành định dạng cấu trúc JSON.

    BASELINE: gọi thật src/parsers/jd_parser.py::parse_jd() (Local LLM +
    fallback rule-based). Nếu module import lỗi hoàn toàn (không nên xảy
    ra trong môi trường đã cài đủ requirements.txt), fallback về mock cũ
    để không chặn toàn bộ pipeline khi demo.
    """
    print("[Agent Node 1] Parsing Job Description...")
    raw_jd = state["raw_jd_text"]

    if _parse_jd_impl is not None:
        parsed_jd = _parse_jd_impl(raw_jd)
        log_msg = "Parsed JD via jd_parser.py (LLM/fallback)"
    else:
        parsed_jd = {
            "required_skills": ["Python", "Docker", "PyTorch"],
            "min_experience": 2,
            "education": "Bachelor",
        }
        log_msg = "jd_parser.py unavailable — used hardcoded mock"

    return {
        "parsed_jd": parsed_jd,
        "execution_logs": state.get("execution_logs", []) + [log_msg],
    }


def candidate_retrieval_node(state: AgentState) -> Dict:
    """Node 2: Truy vấn Top-K từ Vector DB.

    BASELINE: gọi thật src/embeddings/search.py::weighted_hybrid_search_top_k(),
    dùng bảng job_postings (PostgreSQL + pgvector) — KHÔNG PHẢI CV thật,
    xem cảnh báo ở đầu file. Query text được ghép từ parsed_jd để tận
    dụng cả kênh keyword lẫn semantic của hybrid search.

    Nếu DB không kết nối được (Postgres chưa chạy, .env sai), search.py
    tự trả về [] — baseline giữ nguyên hành vi đó và fallback về 2 mock
    candidate cũ để pipeline phía sau (rerank/explain) vẫn có dữ liệu để
    chạy demo end-to-end.
    """
    print("[Agent Node 2] Retrieving Candidates from Vector DB...")
    parsed_jd = state["parsed_jd"]
    raw_jd_text = state.get("raw_jd_text", "")

    query_text = _build_query_from_parsed_jd(parsed_jd, raw_jd_text)

    candidates: List[Dict[str, Any]] = []
    log_msg = ""

    if _search_impl is not None:
        try:
            raw_results = _search_impl(query_text, k=5)
        except Exception as e:
            print(f"[Agent Node 2] search.py lỗi khi gọi: {e}")
            raw_results = []

        if raw_results:
            candidates = [_map_job_posting_to_candidate(r) for r in raw_results]
            log_msg = (
                f"Retrieved {len(candidates)} candidates via weighted_hybrid_search_top_k() "
                "(source: job_postings — NOT real CV data, see module docstring)"
            )
        else:
            log_msg = "search.py trả về rỗng (DB có thể chưa kết nối) — dùng mock fallback"
    else:
        log_msg = "search.py unavailable — used hardcoded mock"

    if not candidates:
        candidates = [
            {"id": "CV01", "name": "Nguyen Van A", "skills": ["Python", "FastAPI"], "exp": 3},
            {"id": "CV02", "name": "Tran Thi B", "skills": ["Python", "Docker", "PyTorch"], "exp": 2},
        ]

    return {
        "retrieved_candidates": candidates,
        "execution_logs": state["execution_logs"] + [log_msg],
    }


# Gioi han do dai raw JD text truoc khi dua vao embedding/hybrid search.
# BGE-M3 co max_seq_length = 1024 TOKEN (xem settings.max_seq_length trong
# embeddings/config.py), khong phai ky tu - nhung de an toan va nhanh hon
# (tranh encode/tokenize JD qua dai gay cham), cat bot truoc o muc KY TU.
# ~4000 ky tu la muc an toan du de giu du ngu canh chinh cua hau het JD
# (kinh nghiem cho thay JD that hiem khi can hon 4000 ky tu dau de nam
# duoc noi dung chinh) ma khong lam qua tai model/chuoi tokenize.
_MAX_JD_CHARS_FOR_EMBEDDING = 4000


def _truncate_for_embedding(text: str, max_chars: int = _MAX_JD_CHARS_FOR_EMBEDDING) -> str:
    """Cat bot raw JD text neu qua dai truoc khi dung lam query cho
    embedding/hybrid search - tranh JD cuc dai lam encode cham bat
    thuong hoac vuot qua max_seq_length cua BGE-M3 (dan den model tu
    cat/warning ngam, kho debug).

    Cat theo RANH GIOI TU (khong cat giua tu) de tranh tao ra tu vo
    nghia o cuoi chuoi, co the anh huong nhe den chat luong embedding.
    """
    text = text.strip()
    if len(text) <= max_chars:
        return text
    truncated = text[:max_chars]
    # Cat lui ve khoang trang gan nhat de khong cat dut giua 1 tu
    last_space = truncated.rfind(" ")
    if last_space > 0:
        truncated = truncated[:last_space]
    return truncated.strip()


def _build_query_from_parsed_jd(parsed_jd: Dict[str, Any], raw_jd_text: str = "") -> str:
    """Dung RAW JD TEXT GOC lam query cho hybrid search (khong ghep them
    parsed_jd/skills nua).

    LICH SU SUA (2 vong):
    1) Ban dau: chi dung parsed_jd (skills/education/min_experience da
       qua LLM trich xuat) de ghep query -> Recall@5 = 0.0000 toan bo.
       Nguyen nhan: parsed_jd bi LLM tom tat qua gon (VD JD "Desktop
       Support Technician" -> required_skills chi con ['Windows', 'Mac',
       'Linux', 'iOS', 'Android'], mat het ngu canh nghe nghiep cu the),
       khien query qua ngan/qua khac biet ve embedding so voi description
       goc, lam semantic search lac huong. debug_search.py da chung minh
       raw description goc tim lai DUNG chinh no o rank 1-2/5.
    2) Thu ghep CA HAI (raw_jd_text + parsed summary) -> dung nhung QUA
       CHAM (query dai hon dang ke lam encode + to_tsquery cham hon ro
       ret, khong dang voi loi ich them duoc vi raw JD da du tin hieu).
    3) (HIEN TAI) Quay ve CHI dung raw_jd_text - vua nhanh vua dung, dung
       dung cach da duoc debug_search.py xac nhan hoat dong tot. parsed_jd
       van duoc tra ve rieng trong state["parsed_jd"] (Node 1) de cac node
       sau/nguoi dung xem, chi khong dung no de ghep query o Node 2 nua.
    """
    raw_jd_text = (raw_jd_text or "").strip()
    if raw_jd_text:
        return _truncate_for_embedding(raw_jd_text)

    # Fallback: khong co raw_jd_text (VD goi ham nay tu noi khac khong co
    # state day du, hoac raw_jd_text rong) -> dung tam summary tu parsed_jd.
    skills = parsed_jd.get("required_skills", [])
    education = parsed_jd.get("education", "")
    min_exp = parsed_jd.get("min_experience", "")

    parts = []
    if skills:
        parts.append(", ".join(skills))
    if education and education != "Not specified":
        parts.append(f"{education} degree")
    if min_exp:
        parts.append(f"{min_exp} years experience")

    return " ".join(parts) if parts else "software engineer"


def _map_job_posting_to_candidate(job_posting: Dict[str, Any]) -> Dict[str, Any]:
    """Ánh xạ tạm 1 row job_posting (title/company/description/hybrid_score)
    sang shape gần với Candidate (id/name/skills/exp) để reranking_node/
    explainable_reasoning_node phía sau không bị KeyError.

    Đây là ánh xạ TẠM THỜI/CÓ CHỦ Ý SAI VỀ NGỮ NGHĨA (job posting không
    phải là candidate) — chỉ để giữ interface ổn định cho tới khi luồng
    CV thật (cv_parser.py + Qdrant search) được nối, xem TODO cuối file.
    """
    return {
        "id": job_posting.get("job_id", "UNKNOWN"),
        "name": job_posting.get("title", "Unknown position"),
        "skills": [],  # job_postings không có cột skills có cấu trúc
        "exp": job_posting.get("experience", ""),
        "_source": "job_postings",
        "_company": job_posting.get("company"),
        "_hybrid_score": job_posting.get("hybrid_score"),
    }


def reranking_node(state: AgentState) -> Dict:
    """Node 3: Dùng Cross-Encoder Reranker để chấm điểm lại.

    VẪN MOCK — nằm ngoài phạm vi 2 baseline này (chưa rõ model
    Cross-Encoder sẽ dùng, xem TODO trong vault
    01-Architecture/LangGraph-Agent-Architecture.md mục 3).
    """
    print("[Agent Node 3] Reranking Candidates using Cross-Encoder...")
    candidates = state["retrieved_candidates"]

    for c in candidates:
        c["rerank_score"] = 0.85  # Mock score từ Cross-Encoder

    sorted_candidates = sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)

    return {
        "reranked_candidates": sorted_candidates,
        "execution_logs": state["execution_logs"] + ["Reranked top candidates (MOCK score)"],
    }


def explainable_reasoning_node(state: AgentState) -> Dict:
    """Node 4: Dùng Local LLM suy luận & giải thích lý do xếp hạng.

    VẪN MOCK (ghép chuỗi string) — nằm ngoài phạm vi 2 baseline này.
    """
    print("[Agent Node 4] Generating Explainable Recommendations via Local LLM...")
    candidates = state["reranked_candidates"]

    final_report = []
    for c in candidates:
        skills = c.get("skills") or []
        skills_text = ", ".join(skills) if skills else "(không có dữ liệu skills có cấu trúc)"
        final_report.append(
            {
                "id": c["id"],
                "name": c["name"],
                "score": c["rerank_score"],
                "reason": f"Khớp các kỹ năng: {skills_text}. Kinh nghiệm: {c.get('exp', 'N/A')}.",
            }
        )

    return {
        "final_ranking_report": final_report,
        "token_usage": {"prompt_tokens": 450, "completion_tokens": 200},
        "execution_logs": state["execution_logs"] + ["Generated final explainable report (MOCK reasoning)"],
    }


def db_logging_node(state: AgentState) -> Dict:
    """Node 5: Lưu vết Log, Token và Kết quả vào Database PostgreSQL.

    VẪN MOCK (chưa có INSERT thật) — nằm ngoài phạm vi 2 baseline này.
    """
    print("[Agent Node 5] Saving logs & results to Database...")

    return {
        "execution_logs": state["execution_logs"] + ["Saved execution state to Postgres DB (MOCK — no real INSERT)"]
    }


# ---------------------------------------------------------------------------
# TODO cho baseline tiếp theo (không thuộc phạm vi 2 baseline hiện tại):
#   1. cv_parser.py (Khánh) — parse CV thật (PDF/DOCX) → structured data
#   2. Viết hàm search cho Qdrant/resume_corpus_cv tương đương search.py,
#      rồi đổi candidate_retrieval_node sang gọi hàm đó thay vì job_postings
#   3. reranking_node → Cross-Encoder thật (chưa chọn model)
#   4. explainable_reasoning_node → gọi thật LOCAL_LLM_URL qua requests.post
#      (khác với jd_parsing_node — node này vẫn ghép chuỗi string)
#   5. db_logging_node → viết INSERT thật vào bảng log riêng (chưa có schema)
# ---------------------------------------------------------------------------
