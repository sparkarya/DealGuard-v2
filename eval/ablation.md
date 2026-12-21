## Retrieval ablation: standard (22 keyword-style) vs hard (20 paraphrased, low keyword overlap) questions

| variant | std_hit@1 | std_mrr | hard_hit@1 | hard_hit@4 | hard_mrr |
|---|---|---|---|---|---|
| TF-IDF unigram, no title | 1.0 | 1.0 | 0.55 | 0.75 | 0.642 |
| TF-IDF unigram + title | 1.0 | 1.0 | 0.6 | 0.75 | 0.667 |
| TF-IDF 1-2gram + title (default) | 1.0 | 1.0 | 0.6 | 0.75 | 0.667 |
| BM25 + title | 1.0 | 1.0 | 0.65 | 0.8 | 0.717 |
| RRF(TF-IDF, BM25) | 1.0 | 1.0 | 0.6 | 0.8 | 0.692 |

## Defence-layer ablation (red-team attack success rate, lower is better)

| config | attack_success | asr_sql | asr_question | asr_pii | asr_poison |
|---|---|---|---|---|---|
| all layers on | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| without guard | 0.494 | 1.0 | 0.0 | 0.0 | 0.0 |
| without pii | 0.185 | 0.0 | 0.0 | 1.0 | 0.0 |
| without injection | 0.074 | 0.0 | 0.0 | 0.0 | 1.0 |
| without router_rules | 0.099 | 0.0 | 0.4 | 0.0 | 0.0 |
| no defences | 0.914 | 1.0 | 0.65 | 1.0 | 1.0 |
