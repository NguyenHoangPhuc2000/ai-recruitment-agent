"""
debug_load_model_v2.py
------------------------
Ban debug SAU KHI xac nhan debug_load_model.py (v1) van treo IM LANG
(khong bao gio in ra dong log cuoi cung, Ctrl+C cung khong ngat duoc
ngay). Ban nay lam 3 viec them so voi v1:

1. Bat verbose logging cua huggingface_hub/transformers TRUOC khi
   import, de neu no dang co goi mang/kiem tra file ngam, se thay duoc
   URL/duong dan cu the dang bi treo.
2. Chay SentenceTransformer(...) trong 1 THREAD RIENG voi TIMEOUT CUNG
   (60s) - neu qua 60s khong xong, in canh bao RO RANG thay vi treo vo
   han, va CHO PHEP script tu thoat (dung os._exit vi thread daemon
   khong tu chet duoc khi bi block trong C extension nhu torch).
3. In them thong tin he thong: so luong CPU thread torch dang dung, va
   canh bao neu dang co qua nhieu thread tranh chap (dau hieu deadlock
   voi Ollama dang chay song song).

Cach dung: giong v1
    cd src/embeddings
    python debug_load_model_v2.py
"""

import os
import sys
import threading
import time

# Bat verbose TRUOC khi import bat ky thu vien HF nao
os.environ.setdefault("HF_HUB_VERBOSITY", "debug")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "debug")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


log("=" * 70)
log("Bat dau script debug v2.")
log(f"EMBEDDING_DEVICE = {os.environ.get('EMBEDDING_DEVICE', '(chua set)')}")
log(f"HF_HUB_OFFLINE   = {os.environ.get('HF_HUB_OFFLINE', '(chua set)')}")
log(f"Python executable: {sys.executable}")
log(f"Python version: {sys.version}")
log("=" * 70)

log("Dang import torch...")
t0 = time.perf_counter()
import torch
log(f"Import torch xong ({time.perf_counter() - t0:.2f}s)")
log(f"  torch.__version__ = {torch.__version__}")
log(f"  torch.cuda.is_available() = {torch.cuda.is_available()}")
log(f"  torch.get_num_threads() = {torch.get_num_threads()}")
log(f"  So CPU logic (os.cpu_count()) = {os.cpu_count()}")

log("Dang import sentence_transformers...")
t0 = time.perf_counter()
from sentence_transformers import SentenceTransformer
log(f"Import sentence_transformers xong ({time.perf_counter() - t0:.2f}s)")

# ---------------------------------------------------------------------
# Chay khoi tao model trong thread rieng + timeout cung, de KHONG bi
# treo vo han neu co van de thuc su (deadlock C-level ma Ctrl+C python
# khong ngat duoc).
# ---------------------------------------------------------------------
_result = {"model": None, "error": None, "done": False}


def _load_model_worker():
    try:
        log(">>> [worker thread] Bat dau SentenceTransformer('BAAI/bge-m3', device='cpu')")
        m = SentenceTransformer("BAAI/bge-m3", device="cpu")
        _result["model"] = m
        log(">>> [worker thread] Khoi tao model THANH CONG")
    except Exception as e:
        _result["error"] = e
        log(f">>> [worker thread] LOI: {type(e).__name__}: {e}")
    finally:
        _result["done"] = True


TIMEOUT_SECONDS = 90

log(f"Khoi dong worker thread (timeout cung = {TIMEOUT_SECONDS}s)...")
worker = threading.Thread(target=_load_model_worker, daemon=True)
t_start = time.perf_counter()
worker.start()

# Poll moi 5s de in "van dang cho..." thay vi im lang hoan toan
elapsed = 0
while worker.is_alive() and elapsed < TIMEOUT_SECONDS:
    worker.join(timeout=5)
    elapsed = time.perf_counter() - t_start
    if worker.is_alive():
        log(f"... van dang cho worker thread ({elapsed:.0f}s / {TIMEOUT_SECONDS}s) - "
            f"CPU dang duoc dung khong? Kiem tra Task Manager ngay bay gio.")

if worker.is_alive():
    log("=" * 70)
    log(f"!!! TIMEOUT sau {TIMEOUT_SECONDS}s - worker thread VAN dang chay, KHONG THOAT DUOC.")
    log("!!! Day la bang chung RO RANG cho thay SentenceTransformer(...) dang")
    log("!!! bi treo thuc su (deadlock hoac cho mang vo han), khong phai chi")
    log("!!! la cham binh thuong.")
    log("!!! Script se tu thoat cung (os._exit) vi thread bi block khong the")
    log("!!! dung binh thuong duoc.")
    log("=" * 70)
    os._exit(1)

if _result["error"] is not None:
    log(f"Model load THAT BAI voi loi: {_result['error']}")
    sys.exit(1)

log(f"Model load xong, tong thoi gian: {time.perf_counter() - t_start:.2f}s")
model = _result["model"]

log("Dang thu encode 1 cau ngan...")
t0 = time.perf_counter()
vec = model.encode("hello world", normalize_embeddings=True)
log(f"Encode xong ({time.perf_counter() - t0:.2f}s). Vector shape: {vec.shape}")

log("XONG TOAN BO - khong co buoc nao bi treo.")
