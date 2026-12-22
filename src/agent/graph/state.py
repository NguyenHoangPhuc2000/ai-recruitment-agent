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

class ParsedJD(TypedDict):  # đúng 3 khoá của parsers/jd_schema.JDProfile
    required_skills: List[str]
    min_experience: int
    education: str

class AgentState(TypedDict, total=False):
    # Dùng chung cho 2 agent: cv_to_job (gợi ý việc cho ứng viên — đúng đề) và jd_to_cv (tìm ứng viên cho JD)
    mode: str                        # "cv_to_job" | "jd_to_cv"

    # Đầu vào cv_to_job
    cv_file: str                     # CV upload: PDF / DOCX / ảnh
    cv_raw_text: str                 # hoặc CV đã ở dạng text
    # Trung gian cv_to_job
    parsed_cv: Dict[str, Any]        # cv_parser: name, email, phone, title, years_experience, education, skills
    cv_clean_text: str               # text CV đã lọc chữ ẩn / OCR
    cv_meta: Dict[str, Any]          # source (text_layer|ocr|text), method (llm|fallback), years_source
    retrieved_jobs: List[Dict]       # search.py trên job_postings
    ranked_jobs: List[Dict]

    # Bộ điều khiển agent (agent/graph/controller.py): nhánh điều kiện + thử lại, mỗi quyết định ghi vào agent_decisions
    filters: Dict[str, Any]          # bộ lọc người dùng: market (vn|intl), lang (vi|en), level, max_age_days (search.py)
    human_review: bool               # True = dừng ở review_profile (interrupt) chờ người dùng sửa hồ sơ (web)
    review: Dict[str, Any]           # bản máy đọc / bản đã sửa / trường đổi (do review_profile ghi)
    feedback_consent: bool           # người dùng cho phép lưu text CV làm dữ liệu train (agent/graph/feedback.py)
    parse_attempts: int
    retrieve_attempts: int
    retrieve_strategy: str           # "cv_text" (mặc định, đã đo tốt nhất) | "profile" (chức danh + kỹ năng + học vấn)
    retrieve_status: str             # ok | weak | empty | error
    retrieve_top_sim: float          # cosine top-1 (semantic_sim) của lượt tìm gần nhất
    retrieve_error: str              # lý do lượt tìm gần nhất lỗi (Qdrant + pgvector), hiện trong "Tự điều chỉnh"
    agent_decisions: List[Dict[str, Any]]

    # Tuỳ chọn chung
    top_k: int                       # số kết quả trả về, mặc định 5
    persist: bool                    # False = không ghi agent_runs (vd khi eval)

    # Đầu vào jd_to_cv
    raw_jd_text: str
    cv_files: List[str]              # (tuỳ chọn) đường dẫn CV PDF/DOCX cần kiểm tra
    cv_texts: Dict[str, str]         # CV dạng text: id -> text (Node 2 điền cho các CV tìm được)

    # Kết quả xử lý trung gian
    parsed_jd: ParsedJD              # Output của jd_parser
    jd_issues: List[str]             # invalid_<trường> / missing_required_skills (parsers/jd_schema.py)
    retrieved_candidates: List[Dict] # CV tìm được từ cv_search (Resume.csv, bge-m3 + BM25)
    reranked_candidates: List[Dict]  # Sau khi xếp hạng + áp cv_guard
    cv_integrity: Dict[str, Dict]    # Output của security/cv_guard.py (risk_score, level, findings)
    cv_clean_texts: Dict[str, Dict]  # Text đã lọc chữ ẩn: {'text': ..., 'sparse': ...}

    # Output cuối cùng
    final_ranking_report: List[Candidate]
    career_advice: Dict[str, Any]    # cv_to_job: agent/career.py (skill_gaps, current/next_level, paths)

    # Audit & Monitoring
    token_usage: Dict[str, int]
    execution_logs: List[str]
