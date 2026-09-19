# Phan tich Thong ke Token Input - Dataset Resume (`BAAI/bge-m3`)

## 1. Bang Thong ke Tong quan

| Chi so | Gia tri |
|---|---|
| Tong so dong du lieu (CV hop le) | 2,483 |
| Tong so token toan bo tap du lieu | 3,117,564 |
| Token trung binh (Mean) | 1255.56 |
| Token nho nhat (Min) | 161 |
| Token lon nhat (Max) | 7,972 |
| Trung vi (Median) | 1173.00 |
| Phan vi P95 | 2165.00 |
| Phan vi P99 | 3281.96 |

## 2. Danh gia Nguong Ngu canh (Context Window Thresholds)

Tokenizer cua `BAAI/bge-m3` ho tro toi da **8,192 token**.

| Nguong token | So luong CV <= nguong | Ty le (%) |
|---|---|---|
| <= 512 token | 176 | 7.1% |
| <= 1,024 token | 704 | 28.4% |
| <= 2,048 token | 2,321 | 93.5% |
| <= 4,096 token | 2,471 | 99.5% |
| <= 8,192 token | 2,483 | 100.0% |
| **> 8,192 token (vuot nguong bge-m3)** | **0** | **0.0%** |

## 3. Bang Preview 10 dong dau tien

| ID | Category | Char Count (Clean) | Word Count | Token Count | Exceeds 8192? |
|---|---|---|---|---|---|
| 16852973 | HR | 5,011 | 665 | 1,017 | Khong |
| 22323967 | HR | 5,159 | 697 | 1,022 | Khong |
| 33176873 | HR | 7,345 | 1,017 | 1,551 | Khong |
| 27018550 | HR | 2,643 | 375 | 520 | Khong |
| 17812897 | HR | 8,875 | 1,201 | 1,834 | Khong |
| 11592605 | HR | 5,139 | 660 | 1,073 | Khong |
| 25824789 | HR | 5,014 | 637 | 1,025 | Khong |
| 15375009 | HR | 8,641 | 1,106 | 1,741 | Khong |
| 11847784 | HR | 6,342 | 788 | 1,360 | Khong |
| 32896934 | HR | 5,588 | 709 | 1,161 | Khong |

## 4. De xuat ky thuat cho khau Chunking/Embedding

- Ton tai nhieu CV co do dai lon (P95 > 2048 token). De xuat **chunk_size ~ 800-1000 token**, **chunk_overlap ~ 100-150 token**, va uu tien chia theo ranh gioi muc (section) cua CV (Summary, Experience, Education, Skills) truoc khi chia theo ky tu/cau.
- Khong co CV nao vuot qua nguong 8192 token cua bge-m3, nen ve ly thuyet co the embed nguyen van 1 CV/vector neu muon giu ngu canh toan cuc; tuy nhien chunking theo section van duoc khuyen nghi de tang do chinh xac khi tim kiem ngu nghia (semantic search) o muc chi tiet (vi du: tim ung vien theo 1 ky nang cu the).
- **Goi y cau hinh:** `chunk_size = 900`, `chunk_overlap = 135` (~15%), uu tien tach theo ranh gioi doan/section truoc, roi moi den cau, cuoi cung moi tach theo ky tu (giong logic `RecursiveCharacterTextSplitter` cua LangChain).
