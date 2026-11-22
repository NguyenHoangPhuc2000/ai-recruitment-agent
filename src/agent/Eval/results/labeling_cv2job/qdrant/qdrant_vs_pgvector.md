# Qdrant vs pgvector — retrieve_jobs trên 20 CV, 843 nhãn

| system | ndcg@10 | p@5 | p@10 | mrr@10 | p@5_strict | judged@10 | c_ndcg@10 | c_p@5 |
|---|---|---|---|---|---|---|---|---|
| pgvector | 0.614 | 0.820 | 0.820 | 0.957 | 0.470 | 0.945 | 0.621 | 0.870 |
| qdrant | 0.606 | 0.870 | 0.810 | 0.950 | 0.430 | 0.930 | 0.616 | 0.900 |

Qdrant − pgvector (CI 95% bootstrap ghép cặp): Δndcg@10 -0.008 [-0.094, +0.076]; Δp@5 +0.050 [-0.020, +0.120]; Δc_ndcg@10 -0.005 [-0.088, +0.075]
Trùng top-10 giữa hai hệ: 48%
