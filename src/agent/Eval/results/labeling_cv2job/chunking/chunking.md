# Chia đoạn job cho Qdrant — tìm job từ CV (nhãn fit thật)

20 CV, 767 nhãn, corpus 10450 job (tập con của baseline embedding). bge-m3. Điểm job = đoạn cao nhất. Job chưa nhãn = không phù hợp (judged@10 < 1 -> xem cột c_* condensed). Δ so với whole, CI 95% bootstrap ghép cặp theo CV.

| config                |   ndcg@10 |   p@5 |   p@10 |   mrr@10 |   p@5_strict |   judged@10 |   c_ndcg@10 |   c_p@5 | Δndcg@10                | Δp@5                    | Δc_ndcg@10              |
|:----------------------|----------:|------:|-------:|---------:|-------------:|------------:|------------:|--------:|:------------------------|:------------------------|:------------------------|
| whole                 |     0.668 |  0.92 |  0.865 |    0.967 |         0.5  |        1    |       0.668 |    0.92 | nan                     | nan                     | nan                     |
| window                |     0.662 |  0.9  |  0.85  |    0.967 |         0.53 |        1    |       0.662 |    0.9  | -0.007 [-0.055, +0.042] | -0.020 [-0.080, +0.040] | -0.007 [-0.055, +0.042] |
| section               |     0.633 |  0.88 |  0.82  |    0.917 |         0.47 |        1    |       0.633 |    0.88 | -0.035 [-0.079, +0.008] | -0.040 [-0.100, +0.020] | -0.035 [-0.079, +0.008] |
| sparse                |     0.269 |  0.35 |  0.325 |    0.533 |         0.19 |        0.36 |       0.664 |    0.89 | -0.399 [-0.490, -0.309] | -0.570 [-0.690, -0.450] | -0.004 [-0.072, +0.065] |
| section+sparse        |     0.637 |  0.87 |  0.835 |    0.942 |         0.48 |        1    |       0.637 |    0.87 | -0.031 [-0.075, +0.012] | -0.050 [-0.110, +0.000] | -0.031 [-0.075, +0.012] |
| qdrant section        |     0.633 |  0.88 |  0.82  |    0.917 |         0.47 |        1    |     nan     |  nan    | -0.035 [-0.079, +0.008] | -0.040 [-0.100, +0.020] | +nan [+nan, +nan]       |
| qdrant section+sparse |     0.638 |  0.87 |  0.84  |    0.942 |         0.48 |        1    |     nan     |  nan    | -0.030 [-0.074, +0.013] | -0.050 [-0.110, +0.000] | +nan [+nan, +nan]       |

- window: 43121 đoạn (4.1/job), nhúng dense+sparse 754 s (72 ms/job).
- section: 48152 đoạn (4.6/job), nhúng dense+sparse 694 s (66 ms/job).
- Qdrant: {"ingest": {"jobs": 10450, "chunks": 48152, "prep_s": 56.6, "encode_s": 699.4, "upsert_s": 109.3}, "points": 48152, "qdrant section p50_ms": 203.1, "qdrant section p95_ms": 1016.8, "qdrant section+sparse p50_ms": 213.9, "qdrant section+sparse p95_ms": 270.9}
