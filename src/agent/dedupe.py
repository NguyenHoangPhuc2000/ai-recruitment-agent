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
