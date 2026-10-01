"""
real_config.py
----------------
Cấu hình riêng cho chế độ chạy baseline trên DATA THẬT:
  - 100 CV thật (PDF) từ src/db/data/data/<NGÀNH>/<id>.pdf
  - JD thật từ bảng job_postings trong Postgres (đã có embedding BGE-M3 sẵn,
    nhưng baseline ở đây tự encode lại từ description để 2 baseline được so
    sánh công bằng như nhau — xem ghi chú trong real_data_loader.py).

QUAN TRỌNG — vì sao tách file config riêng thay vì sửa config.py:
- config.py gốc phục vụ chế độ dataset HuggingFace/synthetic (có cột label
  0/1/2 sẵn). Chế độ data thật có bài toán khác hẳn (retrieval không giám sát,
  relevance suy ra từ keyword ngành nghề) nên tách riêng để không phá vỡ
  đường chạy cũ (--synthetic / --csv / --hf-dataset vẫn hoạt động y nguyên).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Đường dẫn dữ liệu thật
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent          # .../src/baselinemodel
SRC_DIR = ROOT_DIR.parent                             # .../src
PROJECT_ROOT = SRC_DIR.parent                         # .../ai-recruitment-agent

CV_DATA_DIR = SRC_DIR / "db" / "data" / "data"        # .../src/db/data/data/<NGÀNH>/*.pdf
RESULTS_DIR = ROOT_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Lấy mẫu CV (rải đều theo ngành, giống notebook cv_processing_pipeline)
# ---------------------------------------------------------------------------
CV_SAMPLE_SIZE = 100
RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# Lấy mẫu JD từ Postgres (giới hạn để baseline semantic không quá chậm khi
# encode bằng bge-m3 trên CPU — người dùng đã xác nhận dùng mẫu ~500 JD)
# ---------------------------------------------------------------------------
JD_POOL_SIZE = 500

# ---------------------------------------------------------------------------
# Relevance = weak/proxy label theo keyword ngành nghề (KHÔNG phải nhãn fit
# thật). title của job_postings không có cột category riêng, nên suy ra bằng
# cách match keyword tiếng Anh tự nhiên của tên thư mục CV vào title JD.
# Xem thảo luận: bảng job_postings không có cột category/ngành.
# ---------------------------------------------------------------------------
CATEGORY_KEYWORDS = {
    "ACCOUNTANT": [
        "accountant", "accounting", "auditor", "bookkeeper", "tax consultant",
        "cpa", "accounts payable", "accounts receivable", "general ledger"
    ],
    "ADVOCATE": [
        "advocate", "lawyer", "attorney", "legal counsel", "paralegal",
        "solicitor", "barrister", "litigator", "legal advisor", "compliance officer"
    ],
    "AGRICULTURE": [
        "agriculture", "agricultural", "farm", "farmer", "agronomist",
        "horticulture", "livestock", "agribusiness", "crop specialist", "forestry"
    ],
    "APPAREL": [
        "apparel", "fashion", "garment", "textile", "clothing",
        "pattern maker", "merchandiser", "stylist", "footwear", "tailor"
    ],
    "ARTS": [
        "artist", "art director", "fine art", "illustrator", "animator",
        "curator", "sculptor", "painter", "creative director", "visual artist"
    ],
    "AUTOMOBILE": [
        "automobile", "automotive", "auto mechanic", "vehicle technician",
        "car dealer", "ev", "fleet management", "powertrain", "chassis"
    ],
    "AVIATION": [
        "aviation", "pilot", "airline", "aircraft", "flight attendant",
        "cabin crew", "aerospace", "air traffic controller", "avionics"
    ],
    "BANKING": [
        "banking", "bank teller", "bank", "loan officer", "credit analyst",
        "commercial banking", "retail banking", "mortgage specialist", "branch manager"
    ],
    "BPO": [
        "bpo", "call center", "call centre", "customer service representative",
        "csr", "telemarketing", "help desk", "inbound agent", "outbound agent", "technical support"
    ],
    "BUSINESS-DEVELOPMENT": [
        "business development", "biz dev", "bdr", "partnership manager",
        "strategic partnerships", "market expansion", "lead generation", "growth manager"
    ],
    "CHEF": [
        "chef", "cook", "culinary", "sous chef", "head chef",
        "pastry chef", "line cook", "kitchen manager", "catering", "gastronomy"
    ],
    "CONSTRUCTION": [
        "construction", "site engineer", "civil engineer", "project engineer",
        "quantity surveyor", "estimator", "structural engineer", "site supervisor", "contractor"
    ],
    "CONSULTANT": [
        "consultant", "consulting", "advisory", "management consultant",
        "strategy consultant", "business analyst", "operations consultant"
    ],
    "DESIGNER": [
        "designer", "design", "graphic designer", "ui designer", "ux designer",
        "product designer", "web designer", "interior designer", "industrial designer"
    ],
    "DIGITAL-MEDIA": [
        "digital media", "social media", "content creator", "copywriter",
        "seo specialist", "digital marketer", "content strategist", "media planner", "influencer marketing"
    ],
    "ENGINEERING": [
        "engineer", "engineering", "mechanical engineer", "electrical engineer",
        "mechatronics", "chemical engineer", "rd engineer", "industrial engineer"
    ],
    "FINANCE": [
        "finance", "financial analyst", "financial", "investment banker",
        "portfolio manager", "risk management", "wealth manager", "equity research", "treasury"
    ],
    "FITNESS": [
        "fitness", "personal trainer", "gym instructor", "fitness coach",
        "yoga instructor", "pilates instructor", "strength and conditioning", "aerobics", "nutrition coach"
    ],
    "HEALTHCARE": [
        "healthcare", "nurse", "medical", "clinical", "physician",
        "doctor", "pharmacist", "therapist", "radiologist", "surgeon", "dentist"
    ],
    "HR": [
        "human resources", "hr generalist", "hr manager", "recruiter",
        "talent acquisition", "people operations", "compensation and benefits", "c&b", "hrbp"
    ],
    "INFORMATION-TECHNOLOGY": [
        "information technology", "software engineer", "software developer",
        "it support", "system administrator", "data engineer", "developer",
        "devops", "cloud architect", "data scientist", "qa engineer", "full stack", "backend", "frontend"
    ],
    "PUBLIC-RELATIONS": [
        "public relations", "pr specialist", "communications", "corporate communications",
        "media relations", "press officer", "brand manager", "crisis communications"
    ],
    "SALES": [
        "sales", "account executive", "sales representative", "inside sales",
        "outside sales", "sales manager", "business sales", "b2b sales", "key account manager"
    ],
    "TEACHER": [
        "teacher", "teaching", "instructor", "tutor", "lecturer",
        "professor", "educator", "academic coordinator", "special education", "trainer"
    ],
}

# ---------------------------------------------------------------------------
# Evaluation — dùng lại K_VALUES/RELEVANCE_THRESHOLD từ config.py gốc để
# đồng bộ với evaluation.py (không định nghĩa trùng ở đây).
# ---------------------------------------------------------------------------
sys.path.insert(0, str(ROOT_DIR))
import config as _base_config  # noqa: E402

K_VALUES = _base_config.K_VALUES
RELEVANCE_THRESHOLD = 1  # nhị phân: 1 = cùng ngành (relevant), 0 = khác ngành

# ---------------------------------------------------------------------------
# Baseline 1 (lexical) — dùng lại tham số BM25 gốc
# ---------------------------------------------------------------------------
LEXICAL_METHOD = _base_config.LEXICAL_METHOD
BM25_K1 = _base_config.BM25_K1
BM25_B = _base_config.BM25_B

# ---------------------------------------------------------------------------
# Baseline 2 (semantic) — dùng lại đúng model bge-m3 khớp với embedding đã
# lưu trong Postgres (BAAI/bge-m3, dim=1024), nhưng ép CPU theo .env
# (EMBEDDING_DEVICE=cpu) vì GPU 4GB đang chia sẻ với Ollama.
#
# QUYET DINH max_seq_length=512 (đã A/B test thực tế bằng compare_seqlen.py
# trên CÙNG 1 dataset cố định — 100 CV x 500 JD — để loại nhiễu do
# Postgres setseed()+ORDER BY random() không đảm bảo tái lập tuyệt đối
# giữa các lần chạy):
#
#   seqlen   Precision@10  Recall@10  HitRate@10  nDCG@10
#   256      0.159         0.186      0.64         0.218
#   512      0.160         0.200      0.59         0.221   <- tốt nhất tong the
#   1024     0.149         0.190      0.56         0.204
#
# Kết quả KHÔNG đơn điệu: 256 quá ngắn (check_cv_length.py cho thấy
# 100% CV bị cắt, mất trung bình ~1134 token — thường rơi đúng vào phần
# Skills/Experience nằm cuối CV), nhưng 1024 lại quá dài khiến mean-pooling
# của bi-encoder bị "loãng" qua quá nhiều token ít giá trị ngữ nghĩa
# (liệt kê công ty cũ, ngày tháng...). 512 là điểm cân bằng tốt nhất cho
# dataset CV này — thắng cả 256 và 1024 ở Precision/Recall/nDCG@10, chỉ thua
# 256 nhẹ ở HitRate@10 (0.59 vs 0.64).
#
# batch_size giữ nhỏ (4) để tránh lặp lại OOM đã gặp trước đó
# (RuntimeError: tried to allocate 8589934592 bytes ở batch_size=32) —
# batch_size lớn mới là yếu tố chính gây OOM cùng lúc với seq_len dài, vì
# attention scale O(batch × seq_len²). Cộng thêm cache embedding pool JD
# (SemanticBaseline._encode_candidates_cached) giúp pool JD chỉ encode MỘT
# LẦN cho toàn bộ N CV thay vì N lần.
# ---------------------------------------------------------------------------
SEMANTIC_MODEL_NAME = _base_config.SEMANTIC_MODEL_NAME
SEMANTIC_BATCH_SIZE = 4
SEMANTIC_MAX_SEQ_LENGTH = 512
SEMANTIC_DEVICE = os.getenv("EMBEDDING_DEVICE", "cpu")
