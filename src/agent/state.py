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
    
    # Kết quả xử lý trung gian
    parsed_jd: Dict[str, Any]       # Output từ module 
    retrieved_candidates: List[Dict] # Candidate lấy từ Qdrant DB 
    reranked_candidates: List[Dict]  # Kết quả sau Reranker
    
    # Output cuối cùng
    final_ranking_report: List[Candidate]
    
    # Audit & Monitoring 
    token_usage: Dict[str, int]
    execution_logs: List[str]