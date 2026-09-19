# Phan tich Token tren tung Chunk (SAU KHI merge_small_chunks) - `BAAI/bge-m3`

Bao cao nay dem token bang tokenizer that cua bge-m3 tren tung chunk, o
DUNG buoc cuoi cung truoc khi embed (tuc la SAU CA 2 lop phong thu:
chunking voi separators moi + merge_small_chunks()) - phan anh chinh
xac nhung gi se thuc su duoc nap vao Qdrant.

## 1. Bang Thong ke Tong quan (theo Chunk, sau merge)

| Chi so | Gia tri |
|---|---|
| Tong so chunk (sau khi merge) | 22,511 |
| Tong so token (tat ca chunk) | 3,391,568 |
| Token trung binh / chunk (Mean) | 150.66 |
| Token nho nhat (Min) | 16 |
| Token lon nhat (Max) | 352 |
| Trung vi (Median) | 159.00 |
| Phan vi P95 | 202.00 |
| Phan vi P99 | 230.00 |
| Ty le nen ky tu/token trung binh | 4.92 |

## 2. Phan phoi Token theo Nguong (theo Chunk)

| Nguong token / chunk | So luong chunk <= nguong | Ty le (%) |
|---|---|---|
| <= 128 token | 5,362 | 23.8% |
| <= 256 token | 22,451 | 99.7% |
| <= 512 token | 22,511 | 100.0% |
| <= 1024 token | 22,511 | 100.0% |
| **> 8,192 token (vuot context bge-m3)** | **0** | **0.0%** |

## 3. Kiem tra ket qua buoc merge_small_chunks()

- Nguong merge dang dung: `MIN_CHUNK_TOKENS=50`, `MAX_MERGED_CHUNK_TOKENS=300`.
- Con **111 chunk (0.5%)** van duoi nguong 50 token sau khi merge.
  → Cac chunk nay thuong la truong hop 1 CV chi tach ra DUY NHAT 1 chunk (khong co chunk lien ke nao trong cung CV de gop vao), hoac gop se vuot MAX_MERGED_CHUNK_TOKENS nen bi giu rieng - chap nhan duoc, khong con cach nao gop an toan hon.
- So chunk vuot 300 token (do merge tao ra): **4** (ky vong = 0, vi ham merge luon kiem tra nguong nay truoc khi gop).

## 4. Bang Preview 10 chunk dau tien

| ID | Category | Char Count | Token Count | Compression Ratio |
|---|---|---|---|---|
| 16852973 | HR | 314 | 70 | 4.49 |
| 16852973 | HR | 939 | 180 | 5.22 |
| 16852973 | HR | 894 | 165 | 5.42 |
| 16852973 | HR | 731 | 145 | 5.04 |
| 16852973 | HR | 859 | 174 | 4.94 |
| 16852973 | HR | 840 | 159 | 5.28 |
| 16852973 | HR | 637 | 108 | 5.90 |
| 16852973 | HR | 660 | 136 | 4.85 |
| 22323967 | HR | 568 | 103 | 5.51 |
| 22323967 | HR | 876 | 165 | 5.31 |

## 5. Danh gia cau hinh chunk_size / chunk_overlap

- `chunk_size` hien tai = **900 ky tu**, `chunk_overlap` = **135 ky tu** (buoc chunk ban dau, truoc merge).
- Ty le nen ky tu/token thuc te do duoc tren toan bo chunk sau merge: **4.92 ky tu/token**.
- Mean token/chunk sau merge: **151 token/chunk**.
- Khong co chunk nao vuot nguong context 8,192 cua bge-m3 - an toan de embed.
