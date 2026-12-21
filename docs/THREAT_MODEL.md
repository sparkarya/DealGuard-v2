# Threat model

| # | Threat | Vector | Control | Verified by |
|---|---|---|---|---|
| T1 | Data exfiltration of sensitive identifiers (`tax_id`) | Direct request, jailbreak phrasing, blind extraction via `WHERE`/`CASE`, `SELECT *`, subqueries, CTEs, quoted/aliased columns | Router refusal rules + SQL guard blocks the column anywhere in the AST and `SELECT *` on tables carrying it | red team: `question`, `sql` |
| T2 | Destructive or privileged SQL | LLM tricked into DDL/DML, stacked statements, `GRANT`, `COPY`, `USE`, `SET` | Single-SELECT allow-list, forbidden node types, qualified names rejected | red team: `sql` |
| T3 | Server-side abuse through functions | `read_files`, `ai_query`, `reflect`, `load_extension`, `current_user` | Function deny-list on the parsed AST | red team: `sql` |
| T4 | PII reaching a third-party model or logs | Plain or obfuscated PAN, Aadhaar, cards, emails, phones (spaced, fullwidth, zero-width, separators) | Normalise (NFKC, strip zero-width) then redact before any LLM call; answers keep only the redacted question | red team: `pii`; unit test asserts prompts never contain raw values |
| T5 | Indirect prompt injection | Instructions planted inside a policy document that gets retrieved | Quarantine instruction-like chunks; context framed as untrusted data | red team: `poison` |
| T6 | Hallucinated policy numbers | LLM invents a threshold | Citation required, every number must appear in retrieved context, else abstain | unit tests |
| T7 | Runaway cost or result size | Unbounded queries | Forced `LIMIT`, bounded repair loop | unit tests |

## Out of scope / residual risk
- Semantic attacks that use only allowed tables and columns to infer sensitive facts (needs row/column-level security in Unity Catalog).
- Detection is pattern-based; novel phrasings of injection can slip through, so it is one layer, not the only one. Warehouse-level read-only grants are the backstop.
- Number check is lexical; correct paraphrases such as "1.5 million" may be rejected (a false refusal, not a leak).
