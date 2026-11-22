# Tốc độ + chất lượng retrieve_jobs (20 CV, 437 nhãn)

Query = text CV thô 2000 ký tự, sw 0,9 / kw 0,1, top-10. Thời gian = 1 lần gọi search (model đã nạp, cache Postgres ấm). Job chưa nhãn tính là không phù hợp — judged@5 thấp nghĩa là cấu hình bị chấm thiệt.

| config                   |   seconds_median |   seconds_max |   p5 |   p5_strict |   mrr |   judged5 |   pool_fit10 |
|:-------------------------|-----------------:|--------------:|-----:|------------:|------:|----------:|-------------:|
| probes=1, tf, all        |            5.096 |        36.272 | 0.83 |        0.42 | 0.835 |      1    |         7.7  |
| probes=1, idf, all       |            3.296 |         7.404 | 0.82 |        0.41 | 0.835 |      0.99 |         7.6  |
| probes=1, idf, semantic  |            2.376 |         4.581 | 0.83 |        0.42 | 0.835 |      1    |         7.4  |
| probes=10, idf, semantic |            2.91  |        11.423 | 0.57 |        0.31 | 0.662 |      0.63 |         5.65 |
