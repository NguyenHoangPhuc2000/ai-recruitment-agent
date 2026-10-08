from typing import List, Optional
from pydantic import BaseModel, Field


class HighlightItem(BaseModel):
    """Thông tin vị trí từ khóa phục vụ cho Frontend Highlight."""
    skill_name: str = Field(description="Tên kỹ năng")
    matched_text: str = Field(description="Đoạn văn bản thực tế trong CV")
    status: str = Field(description="Trạng thái: matched / missing / partial")
    confidence_score: float = Field(default=1.0, ge=0.0, le=1.0)


class SkillMatchAnalysis(BaseModel):
    """Kết quả phân tích độ tương thích Kỹ năng giữa CV và JD."""
    candidate_name: Optional[str] = Field(default="Unknown", description="Tên ứng viên")
    matched_skills: List[HighlightItem] = Field(default_factory=list, description="Danh sách kỹ năng khớp")
    missing_skills: List[str] = Field(default_factory=list, description="Danh sách kỹ năng thiếu")
    overall_match_score: float = Field(ge=0.0, le=100.0, description="Thang điểm phù hợp 0 - 100")
    reasoning: str = Field(description="Giải thích chi tiết lý do đánh giá")


class ExtractedCVData(BaseModel):
    """Schema dữ liệu bóc tách từ CV - Dùng để Validate."""
    full_name: str = Field(description="Họ và tên ứng viên")
    email: Optional[str] = Field(default=None, description="Email liên hệ")
    phone: Optional[str] = Field(default=None, description="Số điện thoại")
    skills: List[str] = Field(min_length=1, description="Danh sách kỹ năng kỹ thuật/mềm")
    years_of_experience: float = Field(ge=0.0, description="Số năm kinh nghiệm làm việc")