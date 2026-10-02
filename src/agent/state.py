from typing import TypedDict, List, Dict, Any

class Candidate(TypedDict):
    id: str
    name: str
    skills: List[str]
    experience_years: float
    score: float
    reason: str

class AgentState(TypedDict):
    # Đầu vào
    raw_jd_text: str
    cv_files: List[str]              # (tuỳ chọn) đường dẫn CV PDF/DOCX cần kiểm tra
    cv_texts: Dict[str, str]        # (tuỳ chọn) CV đã ở dạng text: id -> text
    
    # Kết quả xử lý trung gian
    parsed_jd: Dict[str, Any]       # Output từ module 
    retrieved_candidates: List[Dict] # Candidate lấy từ Qdrant DB 
    reranked_candidates: List[Dict]  # Kết quả sau Reranker
    cv_integrity: Dict[str, Dict]    # Output của security/cv_guard.py (risk_score, level, findings)
    cv_clean_texts: Dict[str, Dict]  # Text đã lọc chữ ẩn: {'text': ..., 'sparse': ...}
    
    # Output cuối cùng
    final_ranking_report: List[Candidate]
    
    # Audit & Monitoring 
    token_usage: Dict[str, int]
    execution_logs: List[str]