"""
build_index.py
----------------
Script DOC LAP, KHONG phu thuoc main.py/argparse - chi lam dung 1 viec:
goi db.build_ivfflat_index_optimized(). Tach rieng de loai tru hoan
toan kha nang van de nam o main.py (dong lenh, argparse, import khac)
thay vi o ban than qua trinh build index.

Chay:
    python build_index.py
"""

import sys
import time

print("[build_index.py] BAT DAU - dong dau tien cua script.", flush=True)
print(f"[build_index.py] Python: {sys.version}", flush=True)
print(f"[build_index.py] Thu muc lam viec hien tai: {__file__}", flush=True)

print("[build_index.py] Dang import db...", flush=True)
_t = time.perf_counter()
import db
print(f"[build_index.py]   OK ({time.perf_counter()-_t:.2f}s)", flush=True)

print("[build_index.py] Goi db.build_ivfflat_index_optimized() ngay bay gio...", flush=True)
_t = time.perf_counter()
db.build_ivfflat_index_optimized()
print(f"[build_index.py] HOAN TAT sau {time.perf_counter()-_t:.2f}s.", flush=True)
