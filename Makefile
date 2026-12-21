.PHONY: install test eval redteam ablation all
install:   ; pip install -e ".[dev]"
test:      ; pytest -q
eval:      ; python -m dealguard.eval --no-llm --gate --out eval/results_no_llm.md
redteam:   ; python -m dealguard.redteam --gate
ablation:  ; python -m dealguard.ablation --out eval/ablation.md
all: test eval redteam ablation
