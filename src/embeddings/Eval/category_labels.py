"""
category_labels.py
-------------------
Weak label JD -> ngành CV (24 ngành trong Resume.csv), dùng chung cho
embedding_benchmark.py và vector_db_tuning.py.

Khác src/baselinemodel/real_config.py ở 1 điểm quan trọng: khớp theo RANH GIỚI TỪ
(regex \\b) thay vì substring. Substring làm "ev" (AUTOMOBILE) khớp nhầm
"d-ev-eloper", "hr" khớp "through", "bank" khớp "bankruptcy"... -> nhãn nhiễu.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Dict, List, Set

CATEGORY_KEYWORDS: Dict[str, List[str]] = {
    "ACCOUNTANT": ["accountant", "accounting", "auditor", "bookkeeper", "tax consultant",
                   "cpa", "accounts payable", "accounts receivable", "general ledger"],
    "ADVOCATE": ["advocate", "lawyer", "attorney", "legal counsel", "paralegal",
                 "solicitor", "barrister", "litigator", "legal advisor", "compliance officer"],
    "AGRICULTURE": ["agriculture", "agricultural", "farm", "farmer", "agronomist",
                    "horticulture", "livestock", "agribusiness", "crop specialist", "forestry"],
    "APPAREL": ["apparel", "fashion", "garment", "textile", "clothing",
                "pattern maker", "merchandiser", "stylist", "footwear", "tailor"],
    "ARTS": ["artist", "art director", "fine art", "illustrator", "animator",
             "curator", "sculptor", "painter", "creative director", "visual artist"],
    "AUTOMOBILE": ["automobile", "automotive", "auto mechanic", "vehicle technician",
                   "car dealer", "ev", "fleet management", "powertrain", "chassis"],
    "AVIATION": ["aviation", "pilot", "airline", "aircraft", "flight attendant",
                 "cabin crew", "aerospace", "air traffic controller", "avionics"],
    "BANKING": ["banking", "bank teller", "bank", "loan officer", "credit analyst",
                "commercial banking", "retail banking", "mortgage specialist", "branch manager"],
    "BPO": ["bpo", "call center", "call centre", "customer service representative",
            "csr", "telemarketing", "help desk", "inbound agent", "outbound agent", "technical support"],
    "BUSINESS-DEVELOPMENT": ["business development", "biz dev", "bdr", "partnership manager",
                             "strategic partnerships", "market expansion", "lead generation", "growth manager"],
    "CHEF": ["chef", "cook", "culinary", "sous chef", "head chef",
             "pastry chef", "line cook", "kitchen manager", "catering", "gastronomy"],
    "CONSTRUCTION": ["construction", "site engineer", "civil engineer", "project engineer",
                     "quantity surveyor", "estimator", "structural engineer", "site supervisor", "contractor"],
    "CONSULTANT": ["consultant", "consulting", "advisory", "management consultant",
                   "strategy consultant", "business analyst", "operations consultant"],
    "DESIGNER": ["designer", "graphic designer", "ui designer", "ux designer",
                 "product designer", "web designer", "interior designer", "industrial designer"],
    "DIGITAL-MEDIA": ["digital media", "social media", "content creator", "copywriter",
                      "seo specialist", "digital marketer", "content strategist", "media planner", "influencer marketing"],
    "ENGINEERING": ["engineer", "engineering", "mechanical engineer", "electrical engineer",
                    "mechatronics", "chemical engineer", "industrial engineer"],
    "FINANCE": ["finance", "financial analyst", "financial", "investment banker",
                "portfolio manager", "risk management", "wealth manager", "equity research", "treasury"],
    "FITNESS": ["fitness", "personal trainer", "gym instructor", "fitness coach",
                "yoga instructor", "pilates instructor", "strength and conditioning", "nutrition coach"],
    "HEALTHCARE": ["healthcare", "nurse", "medical", "clinical", "physician",
                   "doctor", "pharmacist", "therapist", "radiologist", "surgeon", "dentist"],
    "HR": ["human resources", "hr generalist", "hr manager", "recruiter",
           "talent acquisition", "people operations", "compensation and benefits", "hrbp"],
    "INFORMATION-TECHNOLOGY": ["information technology", "software engineer", "software developer",
                               "it support", "system administrator", "data engineer", "developer",
                               "devops", "cloud architect", "data scientist", "qa engineer",
                               "full stack", "backend", "frontend"],
    "PUBLIC-RELATIONS": ["public relations", "pr specialist", "communications", "corporate communications",
                         "media relations", "press officer", "brand manager", "crisis communications"],
    "SALES": ["sales", "account executive", "sales representative", "inside sales",
              "outside sales", "sales manager", "b2b sales", "key account manager"],
    "TEACHER": ["teacher", "teaching", "instructor", "tutor", "lecturer",
                "professor", "educator", "academic coordinator", "special education", "trainer"],
}


@lru_cache(maxsize=1)
def _patterns() -> Dict[str, "re.Pattern[str]"]:
    out = {}
    for cat, kws in CATEGORY_KEYWORDS.items():
        alt = "|".join(re.escape(k) for k in sorted(kws, key=len, reverse=True))
        out[cat] = re.compile(rf"\b(?:{alt})\b", flags=re.IGNORECASE)
    return out


def categories_for_title(title: str) -> Set[str]:
    """Tập ngành mà title JD khớp (có thể >1, vd 'Software Engineer' khớp
    cả INFORMATION-TECHNOLOGY và ENGINEERING). Rỗng = không gán được nhãn."""
    return {cat for cat, pat in _patterns().items() if pat.search(title or "")}
