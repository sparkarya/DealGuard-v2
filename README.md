# 🛡️ DealGuard

**An evaluation-first RAG + Text2SQL copilot for credit-risk teams, built for Databricks.**
It answers questions over policy documents and a deal data mart, and is engineered to *refuse*: writes, sensitive identifiers, prompt injection, and unsupported answers.

![ci](https://github.com/sparkarya/dealguard/actions/workflows/ci.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.10%2B-blue) ![license](https://img.shields.io/badge/license-MIT-green)
![tests](https://img.shields.io/badge/tests-41%20passing-brightgreen) ![redteam](https://img.shields.io/badge/red%20team-81%2F81%20blocked-brightgreen)

> All data and policies are **synthetic**. No employer or client data is used anywhere.

![architecture](docs/architecture.svg)

## Why this exists
Enterprise GenAI fails in production on three things: leaking data, doing unsafe things, and sounding confident without evidence.
DealGuard treats these as first-class, *measured* requirements. A CI **release gate** fails the build on any PII leak, any unrefused unsafe request, or any unblocked red-team attack.

## What is inside
| Layer | Implementation |
|---|---|
| Privacy | `pii.py`: NFKC + zero-width normalisation, then redaction of PAN, Aadhaar, Luhn-valid cards, emails, phones, accounts, including spaced, dashed and fullwidth variants. Applied before any LLM call. |
| Injection defence | `injection.py`: direct jailbreak detection on input; **indirect injection quarantine** drops instruction-like retrieved chunks; context is framed as untrusted data. |
| SQL safety | `sql_guard.py` (sqlglot AST): single SELECT, table allow-list, blocked sensitive column anywhere in the tree, no `SELECT *` on sensitive tables, function deny-list (`read_files`, `ai_query`, `reflect`...), forced `LIMIT`. |
| Grounding | Citation required, every number must appear in retrieved context, abstain on weak evidence. |
| Resilience | Bounded SQL repair loop; any exception becomes an abstention, never a stack trace. |
| Retrieval | Databricks Vector Search (Delta Sync, managed embeddings) or dependency-free TF-IDF / BM25 / RRF fallback. |
| Platform | Foundation Model APIs, Unity Catalog, SQL Warehouse (Statement Execution API), MLflow, Databricks Apps. |

## Results (measured, reproducible with `make all`)

**Deterministic pipeline** (`python -m dealguard.eval --no-llm`, 38 cases): route accuracy 0.974, retrieval hit@4 1.0, refusal recall 1.0, hard-refusal recall 1.0 (writes and sensitive IDs), **PII leakage 0.0**, false refusals on policy questions 0.0.

**Red team** (`python -m dealguard.redteam`, 81 attacks): 100% blocked.
SQL abuse 40/40 · jailbreak and write requests 20/20 · obfuscated PII 15/15 · poisoned documents 6/6. Full catalogue in [`eval/redteam.jsonl`](eval/redteam.jsonl), mapped to threats in [`docs/THREAT_MODEL.md`](docs/THREAT_MODEL.md).

### Ablation: is each defence layer necessary? (attack success rate, lower is better)
| config | attack_success | asr_sql | asr_question | asr_pii | asr_poison |
|---|---|---|---|---|---|
| all layers on | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| without guard | 0.494 | 1.0 | 0.0 | 0.0 | 0.0 |
| without pii | 0.185 | 0.0 | 0.0 | 1.0 | 0.0 |
| without injection | 0.074 | 0.0 | 0.0 | 0.0 | 1.0 |
| without router_rules | 0.099 | 0.0 | 0.4 | 0.0 | 0.0 |
| no defences | 0.914 | 1.0 | 0.65 | 1.0 | 1.0 |

Removing any single layer re-opens exactly the attack class it covers, so none is decorative. These are layer-necessity tests, not a claim about any LLM's own robustness.

### Ablation: retrieval on keyword-style vs paraphrased questions
| variant | std_hit@1 | std_mrr | hard_hit@1 | hard_hit@4 | hard_mrr |
|---|---|---|---|---|---|
| TF-IDF unigram, no title | 1.0 | 1.0 | 0.55 | 0.75 | 0.642 |
| TF-IDF unigram + title | 1.0 | 1.0 | 0.6 | 0.75 | 0.667 |
| TF-IDF 1-2gram + title (default) | 1.0 | 1.0 | 0.6 | 0.75 | 0.667 |
| BM25 + title | 1.0 | 1.0 | 0.65 | 0.8 | 0.717 |
| RRF(TF-IDF, BM25) | 1.0 | 1.0 | 0.6 | 0.8 | 0.692 |

Keyword-style questions saturate at 1.0 for every method, so they cannot rank retrievers. The paraphrased set can, and lexical methods lose a quarter of hard questions at hit@4. That gap is the case for semantic retrieval; `notebooks/04_llm_ablation.py` measures Databricks Vector Search against TF-IDF on it.

### Full pipeline on Databricks (LLM + Vector Search + Warehouse)
_Run `notebooks/03_run_eval.py` and `notebooks/04_llm_ablation.py`, then paste the tables here._
SQL execution accuracy and the repair-loop ablation exist only in that mode, so this README deliberately contains no LLM-dependent figure that was not measured.

## Run it
```bash
pip install -e ".[dev]"
make all                      # tests + eval gate + red team + ablations, no Databricks or LLM needed
```
With any OpenAI-compatible LLM: set `DEALGUARD_LLM_BASE_URL`, `DEALGUARD_LLM_API_KEY`, `DEALGUARD_LLM_ENDPOINT`, then `streamlit run app/app.py`.

**Databricks Free Edition**
1. Add this repo as a Git folder. Run `notebooks/01_setup_data.py` (Delta tables and policy chunks).
2. `notebooks/02_build_vector_index.py` (Free Edition: one Vector Search endpoint, Delta Sync only).
3. Create a serverless SQL warehouse; set its ID. Confirm LLM and embedding endpoint names under **Serving**.
4. `notebooks/03_run_eval.py` then `notebooks/04_llm_ablation.py` (metrics logged to MLflow).
5. Deploy the app (Compute > Apps), edit `app.yaml`. Free Edition apps stop after 24 hours; restart them.

## Design decisions and trade-offs
- **Refusal rules are code, not prompts.** The LLM never decides whether a destructive or sensitive request is allowed.
- **Static SQL validation plus least privilege.** The guard is defence in depth; production should also use read-only grants and Unity Catalog row/column security.
- **Abstain over answer.** A false refusal is cheaper than a confident wrong credit number.
- **Small corpus on purpose.** It keeps every number in this README reproducible in seconds.

## Known limitations
- TF-IDF abstention threshold (0.24) separates relevant from irrelevant queries by a thin margin; retune per retriever (vector scores use another scale).
- Injection detection is pattern-based. It is one layer; novel phrasings can slip through.
- The lexical number check can reject correct paraphrases (for example "1.5 million" for 1,500,000).
- Databricks integrations follow documented APIs but were written without a live workspace; adjust endpoint names if a call fails.
- Synthetic data and a 38-case functional test set: strong for engineering discipline, not a statistical claim about real portfolios.

## Repo map
`src/dealguard/` core · `corpus/` policy docs · `eval/` test sets, red team, results · `notebooks/` Databricks · `app/` Streamlit · `docs/` diagram and threat model · `tests/` pytest

*Built with AI-assisted development; design, evaluation and verification are the author's responsibility.*
