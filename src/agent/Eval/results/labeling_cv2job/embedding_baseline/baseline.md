# Baseline Qwen Embedding vs bge-m3 — tìm job từ CV (dense, nhãn fit thật)

20 CV, 854 nhãn 0/1/2. Corpus 10539 job = job đã nhãn + 10000 job ngẫu nhiên (seed 7). Cùng văn bản job, cắt 1024 token. p/mrr: nhãn ≥ 1; _strict: nhãn 2; nDCG gain 2^nhãn − 1. Job chưa nhãn = không phù hợp. c_*: condensed list (bỏ job chưa nhãn rồi chấm, Sakai 2007) — không phạt model vì nhãn gom từ hệ thống bge-m3, nhưng chỉ xếp trên job đã nhãn. Δ so với bge-m3, CI 95% bootstrap ghép cặp theo CV.

| model              |   ndcg@5 |   ndcg@10 |   p@5 |   p@10 |   mrr@10 |   p@5_strict |   judged@5 |   judged@10 |   c_ndcg@10 |   c_p@5 |   c_mrr@10 | Δndcg@10                | Δp@5                    | Δmrr@10                 | Δc_ndcg@10              | Δc_p@5                  |
|:-------------------|---------:|----------:|------:|-------:|---------:|-------------:|-----------:|------------:|------------:|--------:|-----------:|:------------------------|:------------------------|:------------------------|:------------------------|:------------------------|
| bge-m3             |    0.622 |     0.629 |  0.9  |  0.855 |    1     |         0.44 |          1 |           1 |       0.629 |    0.9  |      1     | nan                     | nan                     | nan                     | nan                     | nan                     |
| qwen3-emb-0.6b     |    0.681 |     0.698 |  0.92 |  0.915 |    0.975 |         0.57 |          1 |           1 |       0.698 |    0.92 |      0.975 | +0.069 [-0.019, +0.151] | +0.020 [-0.050, +0.090] | -0.025 [-0.075, +0.000] | +0.069 [-0.019, +0.151] | +0.020 [-0.050, +0.090] |
| bge-m3 (vector DB) |    0.616 |     0.641 |  0.86 |  0.86  |    0.918 |         0.46 |          1 |           1 |       0.641 |    0.86 |      0.918 | +0.012 [-0.047, +0.075] | -0.040 [-0.130, +0.030] | -0.082 [-0.205, +0.000] | +0.012 [-0.047, +0.075] | -0.040 [-0.130, +0.030] |

Trùng top-5 / top-10 giữa bge-m3 và Qwen: 0.22 / 0.28.

- bge-m3: nhúng 10539 job 501 s (48 ms/job), 20 CV 0.6 s, cuda fp16.
- qwen3-emb-0.6b: nhúng 10539 job 1378 s (131 ms/job), 20 CV 1.5 s, cuda fp16.
- openai-3-small: không chạy (thiếu OPENAI_API_KEY hoặc API lỗi / hết quota — xem log). Hệ thống theo đề chạy local, không gọi API thương mại; embedding API chỉ là baseline so sánh.
- gemini-emb-001: không chạy (thiếu GEMINI_API_KEY hoặc API lỗi / hết quota — xem log). Hệ thống theo đề chạy local, không gọi API thương mại; embedding API chỉ là baseline so sánh.
