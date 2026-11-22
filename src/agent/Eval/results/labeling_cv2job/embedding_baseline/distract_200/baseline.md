# Baseline Qwen Embedding vs bge-m3 — tìm job từ CV (dense, nhãn fit thật)

20 CV, 744 nhãn 0/1/2. Corpus 650 job = job đã nhãn + 200 job ngẫu nhiên (seed 7). Cùng văn bản job, cắt 1024 token. p/mrr: nhãn ≥ 1; _strict: nhãn 2; nDCG gain 2^nhãn − 1. Job chưa nhãn = không phù hợp. c_*: condensed list (bỏ job chưa nhãn rồi chấm, Sakai 2007) — không phạt model vì nhãn gom từ hệ thống bge-m3, nhưng chỉ xếp trên job đã nhãn. Δ so với bge-m3, CI 95% bootstrap ghép cặp theo CV.

| model              |   ndcg@5 |   ndcg@10 |   p@5 |   p@10 |   mrr@10 |   p@5_strict |   judged@5 |   judged@10 |   c_ndcg@10 |   c_p@5 |   c_mrr@10 | Δndcg@10                | Δp@5                    | Δmrr@10                 | Δc_ndcg@10              | Δc_p@5                  |
|:-------------------|---------:|----------:|------:|-------:|---------:|-------------:|-----------:|------------:|------------:|--------:|-----------:|:------------------------|:------------------------|:------------------------|:------------------------|:------------------------|
| bge-m3             |    0.682 |     0.679 |  0.89 |  0.85  |    0.967 |         0.53 |       1    |       0.975 |       0.688 |    0.89 |      0.967 | nan                     | nan                     | nan                     | nan                     | nan                     |
| qwen3-emb-0.6b     |    0.683 |     0.666 |  0.89 |  0.805 |    0.935 |         0.57 |       0.98 |       0.88  |       0.703 |    0.9  |      0.938 | -0.013 [-0.072, +0.045] | +0.000 [-0.060, +0.080] | -0.032 [-0.088, +0.000] | +0.015 [-0.047, +0.078] | +0.010 [-0.050, +0.090] |
| gemini-emb-001     |    0.628 |     0.616 |  0.84 |  0.79  |    0.942 |         0.48 |       0.85 |       0.825 |       0.727 |    0.99 |      1     | -0.062 [-0.149, +0.017] | -0.050 [-0.180, +0.070] | -0.025 [-0.100, +0.025] | +0.039 [-0.033, +0.119] | +0.100 [+0.020, +0.210] |
| bge-m3 (vector DB) |    0.638 |     0.668 |  0.86 |  0.875 |    0.918 |         0.49 |       1    |       1     |       0.668 |    0.86 |      0.918 | -0.011 [-0.066, +0.044] | -0.030 [-0.100, +0.030] | -0.048 [-0.138, +0.000] | -0.019 [-0.077, +0.037] | -0.030 [-0.100, +0.030] |

Trùng top-5 / top-10 giữa bge-m3 và Qwen: 0.48 / 0.62.

- bge-m3: nhúng 650 job 39 s (60 ms/job), 20 CV 0.5 s, cuda fp16.
- qwen3-emb-0.6b: nhúng 650 job 108 s (166 ms/job), 20 CV 1.5 s, cuda fp16.
- gemini-emb-001: nhúng 650 job 1129 s (1736 ms/job), 20 CV 2.1 s, api.
- openai-3-small: không chạy (chưa có OPENAI_API_KEY). Hệ thống theo đề chạy local, không gọi API thương mại; embedding API chỉ là baseline so sánh.
