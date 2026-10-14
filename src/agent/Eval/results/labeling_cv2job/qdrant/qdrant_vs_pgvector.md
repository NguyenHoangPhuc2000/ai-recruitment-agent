# Qdrant vs pgvector — retrieve_jobs trên 20 CV, 744 nhãn

| system | ndcg@10 | p@5 | p@10 | mrr@10 | p@5_strict | judged@10 | c_ndcg@10 | c_p@5 |
|---|---|---|---|---|---|---|---|---|
| pgvector | 0.609 | 0.860 | 0.765 | 0.957 | 0.470 | 0.880 | 0.610 | 0.870 |
| qdrant | 0.423 | 0.570 | 0.520 | 0.815 | 0.290 | 0.585 | 0.488 | 0.840 |

Qdrant − pgvector (CI 95% bootstrap ghép cặp): Δndcg@10 -0.186 [-0.290, -0.093]; Δp@5 -0.290 [-0.410, -0.170]; Δc_ndcg@10 -0.123 [-0.213, -0.042]
Trùng top-10 giữa hai hệ: 47%
