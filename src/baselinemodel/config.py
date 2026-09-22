"""
config.py
---------
Cấu hình dùng chung cho toàn bộ pipeline đánh giá 2 baseline
(Lexical: TF-IDF/BM25  |  Semantic: SBERT / BGE-M3).

Chỉnh các giá trị bên dưới cho phù hợp với dataset và tài nguyên máy của bạn.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"
DATA_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
# HuggingFace dataset dùng trong Capstone (public, 8k pairs, label 0/1/2)
HF_DATASET_NAME = "cnamuangtoun/resume-job-description-fit"

# Tên cột trong dataset gốc -> đổi lại cho khớp nếu HF đổi tên cột
COLUMN_RESUME = "resume_text"
COLUMN_JD = "job_description_text"
COLUMN_LABEL = "label"  # 0 = No Fit, 1 = Potential Fit, 2 = Good Fit

# Số ứng viên "nhiễu" (negative JD) lấy thêm cho mỗi query CV khi dataset gốc
# chỉ có 1 cặp (CV, JD) --> cần dựng lại thành bài toán retrieval (1 CV vs N JD)
NUM_NEGATIVES_PER_QUERY = 20

# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
K_VALUES = [3, 5, 10]          # Precision@K, Recall@K, Hit Rate@K, nDCG@K
RELEVANCE_THRESHOLD = 1        # label >= threshold được coi là "relevant" cho Precision/Recall/HitRate nhị phân
RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# Baseline 1: Lexical (TF-IDF / BM25)
# ---------------------------------------------------------------------------
LEXICAL_METHOD = "bm25"        # "bm25" hoặc "tfidf"
BM25_K1 = 1.5
BM25_B = 0.75

# ---------------------------------------------------------------------------
# Baseline 2: Semantic (Dense Bi-Encoder)
# ---------------------------------------------------------------------------
# Model mặc định theo đúng lựa chọn trong Capstone Project Document (Slide 6 / Phần Base Model)
SEMANTIC_MODEL_NAME = "BAAI/bge-m3"
# Nếu máy yếu / chỉ cần baseline nhanh, có thể đổi sang:
#   "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
SEMANTIC_BATCH_SIZE = 32
SEMANTIC_MAX_SEQ_LENGTH = 2048  # BGE-M3 hỗ trợ tới 8192, giảm xuống để tiết kiệm VRAM khi cần
SEMANTIC_DEVICE = "cuda"        # đổi thành "cpu" nếu không có GPU
