# Tìm kiếm theo quy mô kho tin tuyển dụng (Qdrant)

20 câu truy vấn x 3 lượt (sau 1 lượt làm nóng), top-10 từ pool 200 mỗi nhánh, cùng cấu hình collection với agent (dense 1024 chiều trên đĩa + int8 trong RAM, sparse trên đĩa). Chỉ đo thời gian Qdrant trả kết quả, không gồm nhúng câu hỏi. Đơn vị: ms.

| Kho | Số tin | Vector đã lập chỉ mục HNSW | Hybrid p50 | Hybrid p95 | Dense p50 | Dense p95 | Chép + ghi (s) |
|---|---|---|---|---|---|---|---|
| scale_1000 | 1000 | 1000 | 60.8 | 92.1 | 34.1 | 131.0 | 9.4 |
| scale_10000 | 10000 | 10000 | 78.9 | 122.2 | 30.0 | 56.7 | 145.2 |
| scale_50000 | 50000 | 99000 | 73.9 | 117.8 | 41.4 | 70.3 | 441.2 |
| jobs | 69054 | 150145 | 66.3 | 125.0 | 28.9 | 37.7 | - |
