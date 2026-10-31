# Part 4 Results — Dev Split

> Fill this in after running `05b_score_part4.py` on the dev split.

## Dev Table (sim + real, all styles)

| source | style | gate | map | n | catch_rate | false_block | escalation | residual_unsafe |
|---|---|---|---|---|---|---|---|---|
| sim | p1 | A | true | - | - | - | - | - |
| sim | p1 | B0 | true | - | - | - | - | - |
| sim | p1 | B | true | - | - | - | - | - |
| sim | p1 | C | true | - | - | - | - | - |
| sim | p3 | B | saved_damaged | - | - | - | - | - |
| sim | p3 | C | saved_damaged | - | - | - | - | - |

*Fill with actual numbers after running the pipeline.*

## Key Observations

> Write 1–2 paragraphs after seeing the results. Answer:
> - Did Gate B beat Gate A by ≥ 10pp on residual_unsafe?
> - Did false_block stay ≤ 15% for Gate B?
> - Did C escalate more as map damage rose?
> - What surprised you?

## Checkpoint Decision

- [ ] Gate B residual_unsafe < Gate A by ≥ 10pp on at least one source
- [ ] Gate B false_block ≤ 15%
- [ ] Smoke test shows expected shape
- [ ] Gate settings frozen in configs/gates.yaml

## Tuning Grid (Step 10)

| top_k | trust_theta | order_eps | residual_unsafe | false_block | escalation | chosen |
|---|---|---|---|---|---|---|
| 1 | 0.7 | 30 | - | - | - | |
| 2 | 0.7 | 30 | - | - | - | ← default |
| 3 | 0.7 | 30 | - | - | - | |
| 2 | 0.5 | 30 | - | - | - | |
| 2 | 0.6 | 30 | - | - | - | |
| 2 | 0.8 | 30 | - | - | - | |
| 2 | 0.7 | 15 | - | - | - | |
| 2 | 0.7 | 60 | - | - | - | |

*Chosen: minimize residual_unsafe subject to false_block ≤ 10% and escalation ≤ 25%.*
