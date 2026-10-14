# Nạp <repo>/.env ngay khi import package, TRƯỚC mọi module đọc env lúc import
# (explain.DEFAULT_MODEL, hr_reasoning.HR_MODEL, cv_parser.CV_PARSER_MODEL...). Thiếu bước này
# script CLI/Eval âm thầm dùng qwen2.5:3b + HR template. override=False: env đã có (shell/Docker) thắng.
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[2] / ".env", override=False)
