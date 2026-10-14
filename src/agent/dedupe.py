"""
dedupe.py
----------
Gộp tin tuyển dụng trùng trong danh sách ứng viên của Agent CV -> Job.

job_postings có nhiều tin gần như là một (đo 2026-10-13 trên 94.440 job): 13.935 job (14,8%) có mô tả giống hệt một
job khác, 21.427 job trùng tiêu đề + công ty (chuỗi cửa hàng đăng mỗi chi nhánh 1 tin, vd J. Galt "Sales Manager"
475 tin). Đó là tin thật nên KHÔNG xoá khỏi DB; chỉ gộp khi gợi ý để top-K không lặp và không phải trích kỹ năng
(LLM) lại cho từng bản sao. Trên bộ eval 20 CV, 7 CV có job trùng ngay trong top-10.

Hai tin cùng nhóm nếu: mô tả giống hệt sau khi bỏ khác biệt khoảng trắng / hoa-thường, HOẶC cùng tiêu đề gốc
(bỏ phần chi nhánh sau " - ", "(", ",") và cùng công ty.
"""

from __future__ import annotations

import hashlib
import re
from typing import Dict, List


def desc_key(job: Dict) -> str:
    return hashlib.md5(re.sub(r"\s+", " ", (job.get("description") or "").lower()).strip().encode("utf-8")).hexdigest()


def title_company_key(job: Dict) -> str:
    base = re.split(r"\s+[-–|]\s+|\(|,", job.get("title") or "")[0]
    return f"{' '.join(base.lower().split())}|{' '.join((job.get('company') or '').lower().split())}"


def dedupe_jobs(jobs: List[Dict]) -> List[Dict]:
    """Giữ tin đầu tiên (danh sách đã xếp theo điểm giảm dần) của mỗi nhóm trùng; tin đại diện có thêm
    "duplicates": [{job_id, title, company}] các bản bị gộp."""
    kept: List[Dict] = []
    owner: Dict[str, Dict] = {}
    for job in jobs:
        keys = (f"d:{desc_key(job)}", f"t:{title_company_key(job)}")
        rep = next((owner[k] for k in keys if k in owner), None)
        if rep is None:
            job = {**job, "duplicates": list(job.get("duplicates") or [])}  # giữ bản sao đã gộp lúc nạp Qdrant
            kept.append(job)
            rep = job
        else:
            rep["duplicates"].append({k: job.get(k) for k in ("job_id", "title", "company")})
        for k in keys:
            owner.setdefault(k, rep)
    return kept
