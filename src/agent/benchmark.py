import time
from typing import Dict, Any
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from src.agent.graph import agent_app


def run_baseline_cosine(cv_text: str, jd_text: str) -> Dict[str, Any]:
    """Phương pháp Baseline truyền thống: Tfidf + Cosine Similarity."""
    start_time = time.time()
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform([cv_text, jd_text])
    sim_score = float(cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0])
    exec_time = time.time() - start_time
    
    return {
        "method": "Baseline (TF-IDF + Cosine)",
        "score": round(sim_score * 100, 2),
        "execution_time_sec": round(exec_time, 4),
        "has_validation": False,
        "provides_structured_skills": False
    }


def run_agent(cv_text: str, jd_text: str) -> Dict[str, Any]:
    """Phương pháp AI Agent tích hợp LangGraph Validation Loop."""
    start_time = time.time()
    initial_state = {
        "cv_text": cv_text,
        "jd_text": jd_text,
        "retry_count": 0,
        "is_valid": False
    }
    
    result = agent_app.invoke(initial_state)
    exec_time = time.time() - start_time
    
    analysis = result.get("analysis_result", {})
    return {
        "method": "AI Agent (LangGraph + Validation Loop)",
        "score": analysis.get("overall_match_score", 0),
        "execution_time_sec": round(exec_time, 4),
        "has_validation": result.get("is_valid", False),
        "retry_count_used": result.get("retry_count", 1) - 1,
        "provides_structured_skills": True,
        "matched_skills_count": len(analysis.get("matched_skills", []))
    }


if __name__ == "__main__":
    sample_cv = """
    Nguyễn Văn A - Python Developer
    Email: angyen@gmail.com | SĐT: 0901234567
    Kinh nghiệm: 3 năm làm việc với Python, FastAPI, Docker, PostgreSQL và LangChain.
    """
    
    sample_jd = """
    Cần tuyển Senior Python Engineer
    Yêu cầu: 3+ năm kinh nghiệm với Python, kinh nghiệm làm việc với FastAPI, Docker, RAG, LangChain.
    """

    print("--- Đang chạy Benchmark ---")
    baseline_res = run_baseline_cosine(sample_cv, sample_jd)
    agent_res = run_agent(sample_cv, sample_jd)

    print("\n--- KẾT QUẢ BENCHMARK ---")
    print(f"1. Baseline: Score = {baseline_res['score']}% | Thời gian = {baseline_res['execution_time_sec']}s")
    print(f"2. Agent:    Score = {agent_res['score']}% | Thời gian = {agent_res['execution_time_sec']}s | Retry count = {agent_res['retry_count_used']}")