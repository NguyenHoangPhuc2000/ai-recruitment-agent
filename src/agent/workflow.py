from langgraph.graph import StateGraph, END
from agent.state import AgentState
from agent.nodes import (
    jd_parsing_node,
    candidate_retrieval_node,
    reranking_node,
    explainable_reasoning_node,
    db_logging_node
)

def build_recruitment_agent():
    # Khởi tạo Graph với State
    workflow = StateGraph(AgentState)
    
    # Thêm các Node vào Đồ thị
    workflow.add_node("parse_jd", jd_parsing_node)
    workflow.add_node("retrieve_candidates", candidate_retrieval_node)
    workflow.add_node("rerank_candidates", reranking_node)
    workflow.add_node("generate_explanation", explainable_reasoning_node)
    workflow.add_node("log_to_db", db_logging_node)
    
    # Thiết lập Luồng thực thi (Edges)
    workflow.set_entry_point("parse_jd")
    workflow.add_edge("parse_jd", "retrieve_candidates")
    workflow.add_edge("retrieve_candidates", "rerank_candidates")
    workflow.add_edge("rerank_candidates", "generate_explanation")
    workflow.add_edge("generate_explanation", "log_to_db")
    workflow.add_edge("log_to_db", END)
    
    # Compile graph
    app = workflow.compile()
    return app

if __name__ == "__main__":
    agent = build_recruitment_agent()
    
    # Test chạy thử Agent
    initial_state = {"raw_jd_text": "Tuyển lập trình viên Python kinh nghiệm 2 năm, biết Docker."}
    result = agent.invoke(initial_state)
    
    print("\n--- KẾT QUẢ AGENT THỰC THI ---")
    print(result["final_ranking_report"])