## All questions

| Configuration | Chunks | Recall@1 | Recall@k | Evid. recall@k | Evid. MRR | Correct | Paraphrased | Acc. when answering | Cit. precision | Faithful | Refusal acc. | Contradictions | p50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25 only | 106 | 0.934 | 0.980 | 0.980 | 0.920 | 0.789 | 0.314 | 0.889 | 0.893 | 1.000 | 0.840 | 0.917 | 1.58 |
| Vector (TF-IDF) only | 106 | 0.927 | 0.980 | 0.980 | 0.917 | 0.789 | 0.314 | 0.889 | 0.893 | 1.000 | 0.840 | 0.917 | 1.46 |
| Hybrid (RRF) | 106 | 0.927 | 0.980 | 0.980 | 0.918 | 0.789 | 0.314 | 0.889 | 0.893 | 1.000 | 0.840 | 0.917 | 1.44 |
| Hybrid + reranker (default) | 106 | 0.954 | 0.980 | 0.980 | 0.931 | 0.789 | 0.314 | 0.889 | 0.893 | 1.000 | 0.840 | 0.917 | 1.71 |
| Hybrid + reranker, chunk 20 words | 220 | 0.940 | 0.974 | 0.967 | 0.903 | 0.777 | 0.257 | 0.900 | 0.931 | 1.000 | 0.823 | 0.917 | 1.13 |
| Hybrid + reranker, chunk 120 words | 61 | 0.940 | 0.980 | 0.980 | 0.940 | 0.789 | 0.314 | 0.882 | 0.884 | 1.000 | 0.846 | 0.917 | 2.37 |

## Held-out test split

| Configuration | Chunks | Recall@1 | Recall@k | Evid. recall@k | Evid. MRR | Correct | Paraphrased | Acc. when answering | Cit. precision | Faithful | Refusal acc. | Contradictions | p50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25 only | 106 | 0.927 | 0.982 | 0.982 | 0.924 | 0.762 | 0.321 | 0.874 | 0.888 | 1.000 | 0.825 | 0.800 | 1.49 |
| Vector (TF-IDF) only | 106 | 0.927 | 0.982 | 0.982 | 0.924 | 0.762 | 0.321 | 0.874 | 0.888 | 1.000 | 0.825 | 0.800 | 1.45 |
| Hybrid (RRF) | 106 | 0.927 | 0.982 | 0.982 | 0.926 | 0.762 | 0.321 | 0.874 | 0.888 | 1.000 | 0.825 | 0.800 | 1.40 |
| Hybrid + reranker (default) | 106 | 0.954 | 0.982 | 0.982 | 0.943 | 0.762 | 0.321 | 0.874 | 0.888 | 1.000 | 0.825 | 0.800 | 1.70 |
| Hybrid + reranker, chunk 20 words | 220 | 0.954 | 0.982 | 0.973 | 0.910 | 0.738 | 0.250 | 0.870 | 0.922 | 1.000 | 0.802 | 0.800 | 1.13 |
| Hybrid + reranker, chunk 120 words | 61 | 0.936 | 0.982 | 0.982 | 0.947 | 0.762 | 0.321 | 0.865 | 0.874 | 1.000 | 0.833 | 0.800 | 2.30 |

## Top-1 stress regime (all questions)

| Configuration | Chunks | Recall@1 | Recall@k | Evid. recall@k | Evid. MRR | Correct | Paraphrased | Acc. when answering | Cit. precision | Faithful | Refusal acc. | Contradictions | p50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25 only | 106 | 0.934 | 0.891 | 0.864 | 0.864 | 0.703 | 0.286 | 0.789 | 0.979 | 1.000 | 0.829 | 0.000 | 0.72 |
| Vector (TF-IDF) only | 106 | 0.927 | 0.884 | 0.861 | 0.861 | 0.697 | 0.257 | 0.788 | 0.978 | 1.000 | 0.823 | 0.000 | 0.72 |
| Hybrid (RRF) | 106 | 0.927 | 0.884 | 0.861 | 0.861 | 0.697 | 0.257 | 0.788 | 0.978 | 1.000 | 0.823 | 0.000 | 0.77 |
| Hybrid + reranker (default) | 106 | 0.954 | 0.911 | 0.887 | 0.887 | 0.709 | 0.257 | 0.791 | 0.986 | 1.000 | 0.834 | 0.000 | 1.07 |
