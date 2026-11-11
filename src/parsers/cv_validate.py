"""
cv_validate.py
---------------
Nhận diện file nộp nhầm / hỏng trước khi chạy agent. Mã lỗi (code) -> thông báo tiếng Việt cho HR:
  bad_signature  nội dung không khớp đuôi file (đổi đuôi giả, file hỏng ngay từ đầu)
  unreadable     mở / đọc file lỗi (DOCX, PDF hỏng, ảnh không giải mã được)
  no_text        không đọc ra chữ nào (PDF toàn ảnh trống, ảnh trắng, OCR rỗng)
  not_cv         có chữ nhưng không giống CV (hoá đơn, sách, bài báo...)

`check_signature(ext, data)` rẻ, chạy ngay lúc upload. `check_text(text)` chạy trên text đã đọc (không đọc file lần 2).
`check_cv_file(path)` = đọc + kiểm hết, dùng cho API /api/validate-cv.

Nhận diện "không phải CV" là heuristic: cần liên hệ (email/sđt), tiêu đề mục CV (ít nhất một mục cốt lõi: kinh nghiệm /
học vấn / kỹ năng) và khoảng thời gian; đo trên
Resume.csv + demo_cvs để không từ chối nhầm CV thật (xem Eval/negative_cv.py).
"""

from __future__ import annotations

import re
import zipfile
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, Optional

from parsers.experience import RANGE_RE

MIN_CHARS = 80
MAX_CHARS = 40000  # CV hiếm khi dài hơn; quá mức này là sách / báo cáo
MESSAGES = {
    "bad_signature": "Nội dung file không khớp với đuôi file (file hỏng hoặc bị đổi đuôi).",
    "unreadable": "Không mở được file (file hỏng hoặc có mật khẩu). Hãy xuất lại CV rồi nộp lại.",
    "no_text": "Không đọc được chữ nào trong file (PDF/ảnh trống hoặc quá mờ). Hãy dùng bản PDF có chữ hoặc ảnh rõ hơn.",
    "not_cv": "File này không giống một CV (thiếu thông tin liên hệ, các mục kinh nghiệm / học vấn / kỹ năng).",
}

_SECTION = re.compile(
    r"\b(experience|work history|employment|education|skills?|summary|objective|profile|projects?|certifications?|"
    r"languages|references|kinh nghiệm|học vấn|kỹ năng|mục tiêu|tóm tắt|dự án|chứng chỉ|ngoại ngữ|"
    r"hoc van|kinh nghiem|ky nang)\b", re.I)
# Mục chỉ CV mới có. "Summary", "Profile", "Projects", "References"... gặp cả ở tài liệu khác: hoá đơn có email + sđt +
# "Issue date - Due date" + "Summary of charges" từng lọt qua. Bắt buộc >= 1 mục cốt lõi: đo 2026-11-10 không loại thêm CV
# nào trong 2.484 CV Resume.csv, 150 CV tổng hợp (diverse / complex / fake) và 14 demo_cvs.
_CORE = re.compile(r"\b(experience|work history|employment|education|skills?|kinh nghiệm|học vấn|kỹ năng|"
                   r"hoc van|kinh nghiem|ky nang)\b", re.I)
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_PHONE = re.compile(r"(?<!\d)(?:\+?\d[\d\s().-]{7,}\d)(?!\d)")


class CVRejected(Exception):
    def __init__(self, code: str, message: Optional[str] = None):
        self.code, self.message = code, message or MESSAGES[code]
        super().__init__(self.message)


def check_signature(ext: str, data: bytes) -> None:
    """Raise CVRejected('bad_signature') nếu đầu file không đúng loại theo đuôi."""
    head = data[:8]
    ok = {".pdf": data[:1024].lstrip().startswith(b"%PDF"), ".png": head.startswith(b"\x89PNG"),
          ".jpg": head.startswith(b"\xff\xd8"), ".jpeg": head.startswith(b"\xff\xd8"),
          ".txt": b"\x00" not in data[:4096]}.get(ext)  # .txt: văn bản dán trực tiếp, không được là file nhị phân
    if ext == ".docx":
        try:
            ok = "word/document.xml" in zipfile.ZipFile(BytesIO(data)).namelist()
        except zipfile.BadZipFile:
            ok = False
    if ok is False:
        raise CVRejected("bad_signature")


def check_text(text: str) -> None:
    """Raise CVRejected('no_text' | 'not_cv') theo text đã đọc."""
    text = text or ""
    if len(text.strip()) < MIN_CHARS:
        raise CVRejected("no_text")
    contact = bool(_EMAIL.search(text) or _PHONE.search(text))
    sections = len({m.group(1).lower() for m in _SECTION.finditer(text)})
    dates = bool(RANGE_RE.search(text))
    if len(text) > MAX_CHARS or not _CORE.search(text) or contact + min(sections, 2) + dates < 3:
        raise CVRejected("not_cv")


def check_cv_file(path: str | Path) -> Dict[str, Any]:
    """{'ok', 'code', 'message', 'chars', 'source'}; không bao giờ raise."""
    from parsers.cv_parser import get_cv_text

    path = Path(path)
    try:
        check_signature(path.suffix.lower(), path.read_bytes())
        got = get_cv_text(path)
    except CVRejected as e:
        return {"ok": False, "code": e.code, "message": e.message, "chars": 0, "source": None}
    except Exception:
        return {"ok": False, "code": "unreadable", "message": MESSAGES["unreadable"], "chars": 0, "source": None}
    try:
        check_text(got["text"])
    except CVRejected as e:
        return {"ok": False, "code": e.code, "message": e.message, "chars": len(got["text"]), "source": got["source"]}
    return {"ok": True, "code": None, "message": "", "chars": len(got["text"]), "source": got["source"]}
