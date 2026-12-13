## All questions

| Configuration | Chunks | Recall@1 | Recall@k | Evid. recall@k | Evid. MRR | Correct | Cit. precision | Faithful | Refusal acc. | Contradictions | p50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25 only | 106 | 0.977 | 1.000 | 1.000 | 0.951 | 0.856 | 0.904 | 1.000 | 0.902 | 0.917 | 2.05 |
| Vector (TF-IDF) only | 106 | 0.969 | 1.000 | 1.000 | 0.947 | 0.856 | 0.904 | 1.000 | 0.902 | 0.917 | 1.42 |
| Hybrid (RRF) | 106 | 0.969 | 1.000 | 1.000 | 0.949 | 0.856 | 0.904 | 1.000 | 0.902 | 0.917 | 1.54 |
| Hybrid + reranker (default) | 106 | 1.000 | 1.000 | 1.000 | 0.961 | 0.856 | 0.904 | 1.000 | 0.902 | 0.917 | 1.85 |
| Hybrid + reranker, chunk 20 words | 220 | 0.985 | 0.992 | 0.992 | 0.944 | 0.843 | 0.940 | 1.000 | 0.889 | 0.917 | 1.22 |
| Hybrid + reranker, chunk 120 words | 61 | 0.985 | 1.000 | 1.000 | 0.969 | 0.856 | 0.895 | 1.000 | 0.908 | 0.917 | 2.52 |

## Held-out test split

| Configuration | Chunks | Recall@1 | Recall@k | Evid. recall@k | Evid. MRR | Correct | Cit. precision | Faithful | Refusal acc. | Contradictions | p50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25 only | 106 | 0.968 | 1.000 | 1.000 | 0.957 | 0.830 | 0.909 | 1.000 | 0.884 | 0.800 | 2.01 |
| Vector (TF-IDF) only | 106 | 0.968 | 1.000 | 1.000 | 0.958 | 0.830 | 0.909 | 1.000 | 0.884 | 0.800 | 1.39 |
| Hybrid (RRF) | 106 | 0.968 | 1.000 | 1.000 | 0.960 | 0.830 | 0.909 | 1.000 | 0.884 | 0.800 | 1.49 |
| Hybrid + reranker (default) | 106 | 1.000 | 1.000 | 1.000 | 0.975 | 0.830 | 0.909 | 1.000 | 0.884 | 0.800 | 1.76 |
| Hybrid + reranker, chunk 20 words | 220 | 0.990 | 1.000 | 1.000 | 0.954 | 0.804 | 0.939 | 1.000 | 0.866 | 0.800 | 1.18 |
| Hybrid + reranker, chunk 120 words | 61 | 0.979 | 1.000 | 1.000 | 0.976 | 0.830 | 0.894 | 1.000 | 0.893 | 0.800 | 2.49 |

## Top-1 stress regime (all questions)

| Configuration | Chunks | Recall@1 | Recall@k | Evid. recall@k | Evid. MRR | Correct | Cit. precision | Faithful | Refusal acc. | Contradictions | p50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25 only | 106 | 0.977 | 0.926 | 0.903 | 0.903 | 0.765 | 0.992 | 1.000 | 0.889 | 0.000 | 0.76 |
| Vector (TF-IDF) only | 106 | 0.969 | 0.919 | 0.899 | 0.899 | 0.758 | 0.992 | 1.000 | 0.882 | 0.000 | 0.72 |
| Hybrid (RRF) | 106 | 0.969 | 0.919 | 0.899 | 0.899 | 0.758 | 0.992 | 1.000 | 0.882 | 0.000 | 0.74 |
| Hybrid + reranker (default) | 106 | 1.000 | 0.950 | 0.922 | 0.922 | 0.778 | 1.000 | 1.000 | 0.902 | 0.000 | 1.09 |
