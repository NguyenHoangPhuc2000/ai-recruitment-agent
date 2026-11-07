"""
cv_schema.py
-------------
Schema Pydantic cho hồ sơ CV đã parse (name, email, phone, title, years_experience, education, skills) và hàm
`validate_cv_fields` kiểm tra đầu ra của parser/LLM/người dùng sửa: trường sai định dạng bị bỏ về mặc định (không
làm sập luồng), trường thiếu được báo trong `issues` để UI / báo cáo hiển thị.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

MAX_YEARS = 50
_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_REQUIRED = ("name", "title", "skills")  # thiếu -> issue "missing_<trường>" (không chặn luồng)


class CVProfile(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="ignore")

    name: str = ""
    email: str = ""
    phone: str = ""
    title: str = ""
    years_experience: Optional[int] = None
    education: str = ""
    skills: List[str] = []

    @field_validator("name", "email", "phone", "title", "education", mode="before")
    @classmethod
    def _none_to_empty(cls, v):
        return "" if v is None else v

    @field_validator("email")
    @classmethod
    def _email(cls, v: str) -> str:
        if v and not _EMAIL.match(v):
            raise ValueError("email không hợp lệ")
        return v

    @field_validator("years_experience", mode="before")
    @classmethod
    def _years(cls, v):
        return None if v in ("", None) else v

    @field_validator("years_experience")
    @classmethod
    def _years_range(cls, v: Optional[int]) -> Optional[int]:
        if v is not None and not 0 <= v <= MAX_YEARS:
            raise ValueError(f"số năm ngoài khoảng 0–{MAX_YEARS}")
        return v

    @field_validator("skills", mode="before")
    @classmethod
    def _skills(cls, v):
        if v in (None, ""):
            return []
        if isinstance(v, str):
            v = re.split(r"[,;\n]", v)
        seen, out = set(), []
        for s in v:  # bỏ trùng không phân biệt hoa thường, giữ thứ tự
            s = str(s).strip()
            if s and s.lower() not in seen:
                seen.add(s.lower())
                out.append(s)
        return out


def validate_cv_fields(raw: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    """(fields đã chuẩn hoá, issues). Trường sai bị đặt về mặc định + issue 'invalid_<trường>';
    trường bắt buộc rỗng -> 'missing_<trường>'. Khoá lạ trong `raw` được giữ nguyên."""
    raw = dict(raw or {})
    issues: List[str] = []
    try:
        prof = CVProfile(**raw)
    except ValidationError as e:
        bad = {str(err["loc"][0]) for err in e.errors() if err["loc"]}
        issues += [f"invalid_{f}" for f in sorted(bad)]
        prof = CVProfile(**{k: v for k, v in raw.items() if k not in bad})
    clean = prof.model_dump()
    issues += [f"missing_{f}" for f in _REQUIRED if not clean[f]]
    return {**raw, **clean}, issues
