# Qdrant vs pgvector — retrieve_jobs trên 20 CV, 843 nhãn

| system | ndcg@10 | p@5 | p@10 | mrr@10 | p@5_strict | judged@10 | c_ndcg@10 | c_p@5 |
|---|---|---|---|---|---|---|---|---|
| pgvector | 0.642 | 0.870 | 0.870 | 0.957 | 0.480 | 1.000 | 0.642 | 0.870 |
| qdrant | 0.643 | 0.900 | 0.860 | 0.975 | 0.470 | 1.000 | 0.643 | 0.900 |

Qdrant − pgvector (CI 95% bootstrap ghép cặp): Δndcg@10 +0.001 [-0.075, +0.073]; Δp@5 +0.030 [-0.020, +0.090]; Δc_ndcg@10 +0.001 [-0.075, +0.073]
Trùng top-10 giữa hai hệ: 47%
