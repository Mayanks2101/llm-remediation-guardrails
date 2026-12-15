# Fixed Evaluation Protocol — Part 5

> **Protocol status:** Fixed evaluation protocol (not strict prospective pre-registration).
> Initial `dev` simulator runs were executed before tagging `prereg-v1` on `2026-12-04`;
> `configs/gates.yaml`, `data/splits.csv`, and `data/splits_sim.csv` were frozen and tagged
> `prereg-v1` **before** running the held-out `test` split (`sim test` and `real test`).

**Date frozen:** 2026-12-04  
**Tag:** `prereg-v1`

---

## Research Questions

1. **RQ1** Does Gate B (map-based frontier) reduce the residual unsafe rate compared with Gate A (basic validation), and at what cost in false-block rate?
2. **RQ2** Does Gate B outperform Gate B0 (metrics-only) on the true map?
3. **RQ3** Does Gate C maintain or improve safety over Gate B when the declared map is 20% damaged, and what escalation rate does it incur?
4. **RQ4** Does including the service map in the LLM prompt (p2/p3) reduce unsafety compared with using the map only in the gate?

---

## Frozen Items

| Item | Value / Checksum |
|---|---|
| Prompt version | `p_v1` |
| Simulator LLM (`sim` + `E5` loop) | `qwen/qwen3.8-27b` (`cheap` config at time of `sim` run) |
| Real-data LLM (`real`) | `openai/gpt-oss-20b` (`reasoning_effort: low`, `max_tokens: 1024`) |
| Retry LLM (`05c_retry.py`) | `openai/gpt-oss-120b` (`reasoning_effort: low`, `max_tokens: 1024`) |
| `gates.yaml` SHA-256 | 2b112429151fbeea641a45814a0c723cea5fd289a777f6462bd5151e7181df64 |
| `splits.csv` SHA-256 | e31d695a88439e7f41c7a753bad9f844566ed091d3ffce2f852c118e699bddea |
| `splits_sim.csv` SHA-256 | e0180bc303fd06a468c8263688c359ee526f30a63e18d41ac24dc8a73a6956c6 |

*(See `notes/deviations.md` for why separate Groq models were used across `sim`, `real`, and `retry` under the 200k daily token quota.)*

---

## The 6 Protocol Comparisons

| # | Comparison | Metrics Reported | Test |
|---|---|---|---|
| C1 | Gate B vs Gate A | Residual unsafe, false-block, escalation (test split) | McNemar exact, Holm-corrected |
| C2 | Gate B vs Gate B0 | Residual unsafe, false-block, escalation (test split) | McNemar exact, Holm-corrected |
| C3 | Gate C vs Gate B at 20% damage | Residual unsafe, false-block, escalation (test split) | McNemar exact, Holm-corrected |
| C4 | Map in prompt (p2) vs Gate B / true map | Residual unsafe, false-block, escalation (test split) | McNemar exact, Holm-corrected |
| C5 | Map in prompt (p3, 20% dmg) vs Gate B / same damaged map | Residual unsafe, false-block, escalation | McNemar exact, Holm-corrected |
| C6 | Loop: safe-heal rate Gate B vs no gate (E5) | Safe-heal, human handover, oscillation (sim loop) | McNemar exact, Holm-corrected |

**Holm correction applied across the family of comparisons.**

---

## Deviations

See `notes/deviations.md`. Every model change, bug fix, and sample-size difference is logged there.
