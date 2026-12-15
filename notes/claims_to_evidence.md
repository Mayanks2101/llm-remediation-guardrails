# Claims to Evidence

Every numerical claim in the paper is traced verbatim to an output file in `results/tables/`.
**Reporting rule:** Every `residual_unsafe` claim is paired with `false_block_rate` and `escalation_rate`.

---

## Overview

| Claim | File | Row / Column |
|---|---|---|
| Dataset splits: `sim` (`60` dev, `140` test) and `real` (`60` dev, `140` test) | `results/tables/t_overview.csv` | `source`, `split`, `n` |

---

## LLM Alone (Held-Out `test` Split, `openai/gpt-oss-20b`)

| Claim | File | Row / Column |
|---|---|---|
| "`real` `p1` (`n=140`): `0.636` correct, `0.100` inert, `0.264` unsafe `[0.198, 0.343]`, `23` symptom chases, `92` picked loudest" | `results/tables/e1_llm_alone_test.csv` | `source=real, style=p1` |
| "`real` `p2`/`p3` (`n=140`): `0.629`/`0.621` correct, `0.057`/`0.064` inert, `0.314` unsafe `[0.243, 0.395]`, `22`/`21` symptom chases, `91`/`91` picked loudest" | `results/tables/e1_llm_alone_test.csv` | `source=real, style=p2,p3` |
| "`sim` `p1`–`p3` (`n=140`): `0.293`/`0.293`/`0.264` unsafe (`4`/`3`/`3` symptom chases, `97`/`94`/`92` picked loudest)" | `results/tables/e1_llm_alone_test.csv` | `source=sim, style=p1,p2,p3` |

---

## Gates with True Map & McNemar Tests (Held-Out `test` Split)

| Claim | File | Row / Column |
|---|---|---|
| "`real` `p1`: Gate `A` `0.264` resid, `0.056` fblock, `0.667` acc; `B0` `0.093`, `0.247`, `0.722`; `B` `0.057` (`0.784` catch), `0.393`, `0.659`; `C` `0.000`, `0.775`, `0.579` esc, `0.452` acc" | `results/tables/e2_gates_test.csv` | `source=real, style=p1` |
| "`real` `p2`/`p3`: Gate `B0` acc `0.735`/`0.748` exceeds Gate `B` `0.652`/`0.687`; Gate `C` escalates `0.621`/`0.621` with acc `0.500`/`0.496` vs Gate `A` `0.652`/`0.656`" | `results/tables/e2_gates_test.csv` | `source=real, style=p2,p3` |
| "McNemar `residual_unsafe`: `B vs A` significant on `real` `p1`–`p3` (`p_holm=0.0000`), while `B vs B0` is not significant (`p_holm=1.0000`, `p1` `p_raw=0.2266`)" | `results/tables/e2_mcnemar_test.csv` | `outcome=residual_unsafe, source=real` |
| "McNemar `is_blocked`: `B vs B0` is significant on `real` (`p1` `b=5, c=23, p_raw=0.0009, p_holm=0.0109`; `p2` `0.0366`; `p3` `0.0372`)" | `results/tables/e2_mcnemar_test.csv` | `outcome=is_blocked, source=real` |
| "`sim` `p1`–`p3`: Gate `B` cuts unsafe to `0.264`, `0.236`, `0.200` (`0.000` fblock); wrong-action-type errors leave `0.200`–`0.264` residual unsafe" | `results/tables/e2_gates_test.csv` | `source=sim` |

---

## Damage Curve (`test` Split, 5 Seeds per Rate)

| Claim | File | Row / Column |
|---|---|---|
| "`real` Gate `B` acc (`0.659`) trails Gate `B0` (`0.722`) at `0%` and across all damage types/rates (`0.584`–`0.671` at `20%`, `0.559` at `50%` `reverse`)" | `results/tables/e3_damage_curve_summary.csv` & `t_e3_at20pct.csv` | `source=real, gate=B,B0` |
| "`real` Gate `C` escalation `0.579` at `0%`, `0.490`–`0.674` at `20%`, drops to `0.367` at `50%` `add`; `A1_trust` rises with `delete` only on `sim` (`0.007` to `0.157` at `20%` to `0.374` at `50%`)" | `results/tables/e3_damage_curve_summary.csv` | `source=real/sim, gate=C, cols escalation_mean, a1_trust_mean` |

---

## Map in Prompt vs Gate, Retries, Sensitivity, and RCA Baseline (`test` Split)

| Claim | File | Row / Column |
|---|---|---|
| "`real` `p3` `saved_damaged`: Gate `B` `0.071` resid, `0.414` fblock; Gate `C` `0.014 [0.004, 0.051]` resid, `0.793` fblock, `0.664` esc" | `results/tables/e4_map_vs_gate_test.csv` | `source=real, style=p3, map=saved_damaged` |
| "`real` `p1` retry (`test` only): Gate `B` `64` blocked $\to$ `37` allowed (`13` safe correct, `9` unsafe allowed, `14` `ask_human`, `1` `no_action`) and `27` escalated; Gate `C` `25` blocked $\to$ `11` allowed (`5` correct, `0` unsafe, `6` `ask_human`) and `14` escalated" | `results/tables/t_retry.csv` & `results/retry/cheap__B__p1__real.jsonl` | `gate=B,C, source=real` |
| "`NSigma-MaxZ (k=1)` achieves `0.897` decision accuracy, `0.043 [0.020, 0.090]` residual unsafe, `0.079 [0.039, 0.154]` false-block" | `results/tables/t_rca_baseline_test.csv` | `method=NSigma-MaxZ (k=1)` |
| "`real` `p1` `test` sensitivity across `k=1,2,3` and `trust_theta=0.5,0.6,0.7,0.8`" | `results/tables/t_sensitivity_test.csv` | `gate, top_k, trust_theta` |
