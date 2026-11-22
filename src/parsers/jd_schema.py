"""
jd_schema.py
-------------
Schema Pydantic cho JD đã parse ({required_skills, min_experience, education}, đúng shape agent/state.py mong đợi) và
`validate_jd_fields`: kiểm tra đầu ra của LLM / rule-based. Giống cv_schema.py: trường sai kiểu bị đưa về mặc định (không làm
sập luồng), trường thiếu được báo trong `issues` để log / báo cáo hiển thị.

Khác CV: JD hay không nêu số năm kinh nghiệm hay học vấn, nên hai trường này có mặc định (0, "Not specified") và KHÔNG
tính là thiếu; chỉ `required_skills` rỗng mới là issue 'missing_required_skills'.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

MAX_YEARS = 50
NOT_SPECIFIED = "Not specified"
MAX_SKILLS = 60


class JDProfile(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="ignore")

    required_skills: List[str] = []
    min_experience: int = 0
    education: str = NOT_SPECIFIED

    @field_validator("required_skills", mode="before")
    @classmethod
    def _skills(cls, v):
        if v in (None, ""):
            return []
        if isinstance(v, str):
            v = re.split(r"[,;\n]", v)
        if not isinstance(v, (list, tuple, set)):
            raise ValueError("required_skills phải là danh sách")
        seen, out = set(), []
        for s in v:  # bỏ trùng không phân biệt hoa thường, giữ thứ tự
            s = str(s).strip()
            if s and s.lower() not in seen:
                seen.add(s.lower())
                out.append(s)
        return out[:MAX_SKILLS]

    @field_validator("min_experience", mode="before")
    @classmethod
    def _years(cls, v):
        if v in (None, ""):
            return 0
        if isinstance(v, bool):
            raise ValueError("min_experience không phải số")
        if isinstance(v, str):  # LLM hay trả "3+ years", "2-4 năm": lấy số đầu tiên
            m = re.search(r"\d+", v)
            if not m:
                raise ValueError("min_experience không có số")
            return int(m.group())
        return int(v)

    @field_validator("min_experience")
    @classmethod
    def _years_range(cls, v: int) -> int:
        if not 0 <= v <= MAX_YEARS:
            raise ValueError(f"số năm ngoài khoảng 0–{MAX_YEARS}")
        return v

    @field_validator("education", mode="before")
    @classmethod
    def _edu(cls, v):
        if v is None or (isinstance(v, str) and not v.strip()):
            return NOT_SPECIFIED
        if not isinstance(v, str):
            raise ValueError("education phải là chuỗi")
        return v


def validate_jd_fields(raw: Any) -> Tuple[Dict[str, Any], List[str]]:
    """(JD đã chuẩn hoá đúng 3 khoá, issues). Trường sai bị đặt về mặc định + issue 'invalid_<trường>';
    không có kỹ năng nào -> 'missing_required_skills'. `raw` không phải dict -> JD rỗng + 'invalid_jd'."""
    issues: List[str] = []
    if not isinstance(raw, dict):
        return JDProfile().model_dump(), ["invalid_jd", "missing_required_skills"]
    try:
        prof = JDProfile(**raw)
    except ValidationError as e:
        bad = {str(err["loc"][0]) for err in e.errors() if err["loc"]}
        issues += [f"invalid_{f}" for f in sorted(bad)]
        prof = JDProfile(**{k: v for k, v in raw.items() if k not in bad})
    clean = prof.model_dump()
    if not clean["required_skills"]:
        issues.append("missing_required_skills")
    return clean, issues
