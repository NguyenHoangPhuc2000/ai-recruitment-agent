from typing import TypedDict, List, Dict, Any

class Candidate(TypedDict, total=False):
    id: str
    name: str
    category: str
    score: float
    matched_skills: List[str]
    missing_skills: List[str]
    integrity_level: str
    reason: str

class AgentState(TypedDict, total=False):
    # Đầu vào
    raw_jd_text: str
    top_k: int                       # (tuỳ chọn) số CV trả về, mặc định 5
    persist: bool                    # (tuỳ chọn) False = không ghi agent_runs (vd khi eval)
    cv_files: List[str]              # (tuỳ chọn) đường dẫn CV PDF/DOCX cần kiểm tra
    cv_texts: Dict[str, str]         # CV dạng text: id -> text (Node 2 điền cho các CV tìm được)

    # Kết quả xử lý trung gian
    parsed_jd: Dict[str, Any]        # Output của jd_parser
    retrieved_candidates: List[Dict] # CV tìm được từ cv_search (Resume.csv, bge-m3 + BM25)
    reranked_candidates: List[Dict]  # Sau khi xếp hạng + áp cv_guard
    cv_integrity: Dict[str, Dict]    # Output của security/cv_guard.py (risk_score, level, findings)
    cv_clean_texts: Dict[str, Dict]  # Text đã lọc chữ ẩn: {'text': ..., 'sparse': ...}

    # Output cuối cùng
    final_ranking_report: List[Candidate]

    # Audit & Monitoring
    token_usage: Dict[str, int]
    execution_logs: List[str]
