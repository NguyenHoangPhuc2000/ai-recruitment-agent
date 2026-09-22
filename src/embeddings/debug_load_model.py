"""
debug_load_model.py
---------------------
Script CO LAP TOI DA de tim dung buoc nao dang treo khi load BGE-M3.
KHONG dung agent/workflow.py, KHONG dung search.py, KHONG cham DB -
chi load model va in timestamp tung buoc.

Cach dung:
    cd src/embeddings
    python debug_load_model.py

Neu bi treo, dong Ctrl+C se dung o dung dong dang chay -> biet chinh
xac buoc nao la thu pham (import torch? import sentence_transformers?
SentenceTransformer(...)? hay encode()?).
"""

import os
import sys
import time


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


log("Bat dau script.")
log(f"EMBEDDING_DEVICE = {os.environ.get('EMBEDDING_DEVICE', '(chua set)')}")
log(f"HF_HUB_OFFLINE   = {os.environ.get('HF_HUB_OFFLINE', '(chua set)')}")

log("Dang import torch...")
t0 = time.perf_counter()
import torch
log(f"Import torch xong ({time.perf_counter() - t0:.2f}s). CUDA available: {torch.cuda.is_available()}")

log("Dang import sentence_transformers...")
t0 = time.perf_counter()
from sentence_transformers import SentenceTransformer
log(f"Import sentence_transformers xong ({time.perf_counter() - t0:.2f}s)")

log("Dang khoi tao SentenceTransformer('BAAI/bge-m3', device='cpu')...")
log("(Neu treo o day, day chinh la buoc thu pham - co the la network call")
log(" ngam kiem tra HF Hub, hoac deadlock CPU thread pool voi Ollama)")
t0 = time.perf_counter()
model = SentenceTransformer("BAAI/bge-m3", device="cpu")
log(f"Khoi tao model xong ({time.perf_counter() - t0:.2f}s)")

log("Dang thu encode 1 cau ngan...")
t0 = time.perf_counter()
vec = model.encode("hello world", normalize_embeddings=True)
log(f"Encode xong ({time.perf_counter() - t0:.2f}s). Vector shape: {vec.shape}")

log("XONG TOAN BO - khong co buoc nao bi treo.")
