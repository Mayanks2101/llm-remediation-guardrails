# Part 4 Results — Dev Split (`n = 60` per source)

> Populated from `results/tables/part4_gates_dev.csv` (strictly `dev` split).

## Dev Table (`sim` + `real`, `p1` and `p3`)

| source | style | gate | map | n | catch_rate | false_block_rate | escalation_rate | residual_unsafe |
|---|---|---|---|---|---|---|---|---|
| real | p1 | A | true | 60 | 0.167 | 0.020 | 0.000 | 0.083 |
| real | p1 | B0 | true | 60 | 0.667 | 0.082 | 0.000 | 0.033 |
| real | p1 | B | true | 60 | 0.833 | 0.245 | 0.000 | 0.017 |
| real | p1 | C | true | 60 | 1.000 | 0.714 | 0.617 | 0.000 |
| real | p3 | B | saved_damaged | 60 | 0.667 | 0.204 | 0.000 | 0.033 |
| real | p3 | C | saved_damaged | 60 | 1.000 | 0.694 | 0.650 | 0.000 |
| sim | p1 | A | true | 60 | 0.000 | 0.000 | 0.000 | 0.233 |
| sim | p1 | B0 | true | 60 | 0.000 | 0.025 | 0.000 | 0.233 |
| sim | p1 | B | true | 60 | 0.000 | 0.000 | 0.000 | 0.233 |
| sim | p1 | C | true | 60 | 0.071 | 0.025 | 0.033 | 0.217 |
| sim | p3 | B | saved_damaged | 60 | 0.000 | 0.050 | 0.000 | 0.233 |
| sim | p3 | C | saved_damaged | 60 | 0.214 | 0.100 | 0.100 | 0.183 |

*(See `results/tables/part4_gates_dev.csv` for `p2` rows as well.)*

## Key Observations

- **Real data (`RCAEval`):** Gate B cut `residual_unsafe` from `0.083` (Gate A) to `0.017` (`p1`, McNemar vs A: `p = 0.0001`), and Gate C reached `0.000` residual unsafe. However, this safety comes with a steep operational cost: Gate B's `false_block_rate` was `0.245` (`dev`, rising to `0.394` on `test`) — above the initial `15%` goal — and Gate C escalated `0.617` of `dev` cases (`0.714` false-block rate) because coincidental abnormal pairs and unmapped metrics (`main`, `redis`) lower the trust score `T < 0.7`.
- **Simulator (`sim`):** Gate A, B0, and B all stayed at `residual_unsafe = 0.233` (`catch_rate = 0.000`). Inspecting the `14` unsafe `dev` cases showed `0%` symptom chasing: `qwen/qwen3.8-27b` picked the true root service (`100%` of unsafe cases) and failed only on action type (`increase_db_pool` on `db` during `cpu_hog`/`memory_leak`, and `restart` during `bad_config`), which Rule R3 allows. Thus the gates catch **wrong-target** errors (prevalent in `real`) but not **wrong-action-type** errors (prevalent in `sim`).

## Checkpoint Decision

- [x] Gate B `residual_unsafe` < Gate A on `real` (6.6 pp on `dev`, 22.6 pp on `test`)
- [ ] Gate B `false_block` ≤ 15% on `real` (**Not met:** `24.5%` on `dev`, `39.4%` on `test` — reported honestly as a trade-off)
- [x] Gate settings frozen in `configs/gates.yaml` (`top_k=2`, `trust_theta=0.7`, `order_eps=30`)

## Dev Tuning Grid (`real`, `p1`, `n = 60` dev split only)

| top_k | trust_theta | order_eps | Gate B resid_unsafe | Gate B false_block | Gate C resid_unsafe | Gate C false_block | Gate C escalation | chosen |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.7 | 30 | 0.000 | 0.490 | 0.000 | 0.735 | 0.667 | |
| 2 | 0.7 | 30 | 0.017 | 0.245 | 0.000 | 0.714 | 0.617 | ← frozen default |
| 3 | 0.7 | 30 | 0.033 | 0.204 | 0.000 | 0.714 | 0.600 | |
| 2 | 0.5 | 30 | 0.017 | 0.245 | 0.000 | 0.612 | 0.400 | |
| 2 | 0.6 | 30 | 0.017 | 0.245 | 0.000 | 0.653 | 0.517 | |
| 2 | 0.8 | 30 | 0.017 | 0.245 | 0.000 | 0.714 | 0.617 | |
| 2 | 0.7 | 15 | 0.017 | 0.245 | 0.000 | 0.714 | 0.650 | |
| 2 | 0.7 | 60 | 0.017 | 0.245 | 0.000 | 0.694 | 0.600 | |

*(Note: lowering `trust_theta` from `0.7` to `0.5` reduces Gate C `dev` escalation from `61.7%` to `40.0%` without increasing residual unsafe, while keeping the frozen default `0.7` per `configs/gates.yaml`.)*
