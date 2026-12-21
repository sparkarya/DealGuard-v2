# Model Risk and AI Governance (Synthetic)

## 1. Validation frequency
Tier 1 models must be independently validated every 12 months. Tier 2 models must be validated every 24 months. Material changes trigger an out-of-cycle validation.

## 2. Use of large language models
Large language model outputs shown to customers require human review. Personally identifiable information must be redacted before any text is sent to a language model, and prompts and responses must be logged for audit.

## 3. Evaluation requirements
Any LLM-based assistant must be evaluated against a versioned test set before release, covering accuracy, refusal behaviour and data leakage. A release is blocked when leakage is detected.
