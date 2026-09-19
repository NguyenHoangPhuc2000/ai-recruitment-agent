"""
config.py
==========
Cac hang so cau hinh dung chung cho toan bo tool.
Doi gia tri o day la du, khong can sua cac file khac.
"""

MODEL_NAME = "BAAI/bge-m3"
MAX_CONTEXT_TOKENS = 8192
CONTEXT_THRESHOLDS = [512, 1024, 2048, 4096, 8192]

TEXT_COLUMN = "Resume_str"
CATEGORY_COLUMN = "Category"
ID_COLUMN = "ID"

DEFAULT_INPUT_PATH = "Resume.csv"
DEFAULT_OUTPUT_PATH = "token_analysis_report.md"
