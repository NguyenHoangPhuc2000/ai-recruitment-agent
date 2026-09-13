from agent.state import AgentState
import requests # Dùng để gọi API đến vLLM/Ollama chạy Local
from typing import Dict, Any, List, Optional
# API endpoint đến Local LLM (Chạy Qwen2.5 / Llama 3.1 via Ollama/vLLM)
LOCAL_LLM_URL = "http://localhost:11434/api/generate" 

def jd_parsing_node(state: AgentState) -> Dict:
    """Node 1: Phân tích JD thành định dạng cấu trúc JSON"""
    print("[Agent Node 1] Parsing Job Description...")
    raw_jd = state["raw_jd_text"]
    
    # Ở đây sẽ gọi module parsing  (hoặc gọi Prompt tới Local LLM)
    parsed_jd = {
        "required_skills": ["Python", "Docker", "PyTorch"],
        "min_experience": 2,
        "education": "Bachelor"
    }
    
    return {
        "parsed_jd": parsed_jd,
        "execution_logs": state.get("execution_logs", []) + ["Parsed JD successfully"]
    }

def candidate_retrieval_node(state: AgentState) -> Dict:
    """Node 2: Truy vấn Top-K ứng viên từ Qdrant Vector DB"""
    print("[Agent Node 2] Retrieving Candidates from Vector DB...")
    parsed_jd = state["parsed_jd"]
    
    # Ở đây sẽ gọi module VectorStore 
    # Ví dụ mock data trả về từ Vector DB:
    candidates = [
        {"id": "CV01", "name": "Nguyen Van A", "skills": ["Python", "FastAPI"], "exp": 3},
        {"id": "CV02", "name": "Tran Thi B", "skills": ["Python", "Docker", "PyTorch"], "exp": 2},
    ]
    
    return {
        "retrieved_candidates": candidates,
        "execution_logs": state["execution_logs"] + [f"Retrieved {len(candidates)} candidates"]
    }

def reranking_node(state: AgentState) -> Dict:
    """Node 3: Dùng Cross-Encoder Reranker để chấm điểm lại"""
    print("[Agent Node 3] Reranking Candidates using Cross-Encoder...")
    candidates = state["retrieved_candidates"]
    
    # Logic Rerank đơn giản / tính Cosine Similarity
    for c in candidates:
        c["rerank_score"] = 0.85 # Mock score từ Cross-Encoder
        
    sorted_candidates = sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)
    
    return {
        "reranked_candidates": sorted_candidates,
        "execution_logs": state["execution_logs"] + ["Reranked top candidates"]
    }

def explainable_reasoning_node(state: AgentState) -> Dict:
    """Node 4: Dùng Local LLM suy luận & giải thích lý do xếp hạng (Explainable AI)"""
    print("[Agent Node 4] Generating Explainable Recommendations via Local LLM...")
    candidates = state["reranked_candidates"]
    parsed_jd = state["parsed_jd"]
    
    # Prompt gửi cho Local LLM (Qwen2.5/Llama 3.1)
    final_report = []
    for c in candidates:
        final_report.append({
            "id": c["id"],
            "name": c["name"],
            "score": c["rerank_score"],
            "reason": f"Khớp các kỹ năng: {', '.join(c['skills'])}. Kinh nghiệm {c['exp']} năm đáp ứng yêu cầu."
        })
        
    return {
        "final_ranking_report": final_report,
        "token_usage": {"prompt_tokens": 450, "completion_tokens": 200},
        "execution_logs": state["execution_logs"] + ["Generated final explainable report"]
    }

def db_logging_node(state: AgentState) -> Dict:
    """Node 5: Lưu vết Log, Token và Kết quả vào Database PostgreSQL """
    print("[Agent Node 5] Saving logs & results to Database...")
    
    # Insert state['execution_logs'], state['token_usage'], state['final_ranking_report'] vào Postgres
    
    return {
        "execution_logs": state["execution_logs"] + ["Saved execution state to Postgres DB"]
    }