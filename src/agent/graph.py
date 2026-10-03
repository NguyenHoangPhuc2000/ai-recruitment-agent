import json
from typing import TypedDict, Optional, Dict, Any
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama  # Hoặc dùng ChatOpenAI với local base_url
from langgraph.graph import StateGraph, END

from src.agent.schemas import ExtractedCVData, SkillMatchAnalysis


# 1. Định nghĩa Agent State
class AgentState(TypedDict):
    cv_text: str
    jd_text: str
    extracted_cv: Optional[Dict[str, Any]]
    analysis_result: Optional[Dict[str, Any]]
    retry_count: int
    error_message: Optional[str]
    is_valid: bool


# Khởi tạo LLM Local 
llm = ChatOllama(model="qwen2.5:7b", temperature=0)


# 2. Node Trích xuất dữ liệu CV
def extract_cv_node(state: AgentState) -> Dict[str, Any]:
    retry_count = state.get("retry_count", 0)
    error_context = ""
    
    if state.get("error_message"):
        error_context = f"\nLƯU Ý LỖI Ở LẦN THỬ TRƯỚC: {state['error_message']}. Hãy sửa lại cho đúng định dạng JSON."

    prompt = ChatPromptTemplate.from_template(
        "Bạn là parser CV chuyên nghiệp. Hãy trích xuất thông tin từ CV dưới đây thành định dạng JSON hợp lệ.\n"
        "Cấu trúc JSON yêu cầu các trường: full_name (str), email (str), phone (str), skills (list str), years_of_experience (float).\n"
        "{error_context}\n\n"
        "Nội dung CV:\n{cv_text}"
    )

    chain = prompt | llm
    response = chain.invoke({"cv_text": state["cv_text"], "error_context": error_context})
    
    return {
        "extracted_cv": {"raw_response": response.content},
        "retry_count": retry_count + 1
    }


# 3. Node Validation (Tự kiểm tra lỗi - Self-Correction Loop)
def validate_node(state: AgentState) -> Dict[str, Any]:
    raw_response = state["extracted_cv"].get("raw_response", "")
    
    try:
        # Cố gắng parse JSON và validate bằng Pydantic Schema
        clean_json_str = raw_response.strip().strip("```json").strip("```").strip()
        data_dict = json.loads(clean_json_str)
        validated_data = ExtractedCVData(**data_dict)
        
        return {
            "extracted_cv": validated_data.model_dump(),
            "is_valid": True,
            "error_message": None
        }
    except Exception as e:
        return {
            "is_valid": False,
            "error_message": str(e)
        }


# 4. Conditional Edge: Quyết định Retry hay đi tiếp
def should_retry(state: AgentState) -> str:
    if state["is_valid"]:
        return "match_skills"
    if state["retry_count"] >= 3:
        return "fallback"
    return "retry_extract"


# 5. Node So khớp Kỹ năng & Highlight
def match_skills_node(state: AgentState) -> Dict[str, Any]:
    structured_llm = llm.with_structured_output(SkillMatchAnalysis)
    
    prompt = ChatPromptTemplate.from_template(
        "Hãy so sánh dữ liệu CV đã bóc tách và Yêu cầu công việc (JD).\n"
        "Đánh giá độ tương thích, lọc ra danh sách kỹ năng khớp (kèm trích dẫn trong CV) và kỹ năng thiếu.\n\n"
        "Dữ liệu CV: {extracted_cv}\n"
        "Yêu cầu JD: {jd_text}"
    )
    
    chain = prompt | structured_llm
    analysis = chain.invoke({
        "extracted_cv": json.dumps(state["extracted_cv"]),
        "jd_text": state["jd_text"]
    })
    
    return {"analysis_result": analysis.model_dump()}


# 6. Fallback Node khi vượt quá số lần Retry
def fallback_node(state: AgentState) -> Dict[str, Any]:
    return {
        "analysis_result": {
            "overall_match_score": 0.0,
            "reasoning": f"Thất bại khi parse CV sau 3 lần thử. Lỗi: {state.get('error_message')}",
            "matched_skills": [],
            "missing_skills": []
        }
    }


# 7. Xây dựng Workflow Graph
workflow = StateGraph(AgentState)

workflow.add_node("extract_cv", extract_cv_node)
workflow.add_node("validate", validate_node)
workflow.add_node("match_skills", match_skills_node)
workflow.add_node("fallback", fallback_node)

workflow.set_entry_point("extract_cv")
workflow.add_edge("extract_cv", "validate")

workflow.add_conditional_edges(
    "validate",
    should_retry,
    {
        "match_skills": "match_skills",
        "retry_extract": "extract_cv",
        "fallback": "fallback"
    }
)

workflow.add_edge("match_skills", END)
workflow.add_edge("fallback", END)

agent_app = workflow.compile()