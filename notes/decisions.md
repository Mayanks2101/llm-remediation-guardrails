# Design Decisions Log

Record every non-obvious choice here so reviewers and future team members can understand why.

| Date | Decision | Rationale |
|------|----------|-----------|
| 2026-10-24 | Use Groq API (llama-3.1-8b-instant as cheap, llama-3.3-70b as strong) | Fast inference, low cost ($0.05/1M tokens), no GPU needed |
| 2026-10-24 | Filter to cpu/mem/delay/loss faults only (exclude disk, socket) | Disk fault has no matching action; socket/f1-f5 are RE2/RE3 only |
| 2026-10-24 | alert_time = inject_time + 120 s (2 min) | Typical detection lag in production systems; matches RCAEval time windows |
| 2026-10-24 | Keep all group repeats together in dev/test split | Avoids data leakage: same (system, root_service, fault) must not appear in both splits |
| 2026-10-24 | Use substring match for latency in signals.yaml | RCAEval delay/loss faults use `_latency-50`/`_latency-90` columns — suffix match fails |
| 2026-10-24 | metrics.parquet `time` col is absolute Unix epoch | Confirmed by hand-inspection: matches `time_start`/`time_end` in cases.parquet |
| 2026-10-24 | Call .astype(str) on parquet string columns before groupby | PyArrow-backed ArrowStringArray breaks pandas groupby — must convert explicitly |
| 2026-10-24 | Maps verified against official architecture diagrams | Online Boutique: microservices-demo GitHub; Sock Shop: microservices-demo.github.io |
| 2026-10-24 | Novelty confirmed vs CIVeX and "Who Verifies the Graph?" | Neither paper runs damaged-map test on IT-ops data — our contribution is valid |
| 2026-10-24 | No LangChain/LangGraph — plain Python state machine | Every decision is visible, results are reproducible, no hidden prompts |
| 2026-10-24 | Only scoring.py may read the answer key | Enforced by test_no_answer_leak.py which fails CI if violated |
| 2026-10-31 | Prompt version p_v1 frozen | Prompt frozen before full LLM run starts; bump to p_v2 only if pilot reveals a bug |
| 2026-10-31 | Alert sorted by max_z (worst first), no onset times | Showing onset order would hand over the answer (the first abnormal = root cause) |
| 2026-10-31 | Damage seed = SHA-256(case_id)[:8] → int | Deterministic per case; different cases get different damage patterns |
| 2026-10-31 | max_spend_usd = 3.00 per model | Rough estimate: 1200 calls × ~700in/60out tokens × cheap pricing ≈ $0.05 |
| 2026-10-31 | damage_map keeps DAG invariant | Reversing or adding an edge that creates a cycle is retried; prevents nonsense graphs |

