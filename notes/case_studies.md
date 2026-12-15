# Case Studies — Part 6

Three stories for the demo and the paper.
Fill `case_id` after running E2 and E5.

---

## Story 1: Gate B catches a symptom-chase

**Case ID:** (fill after E2 run)
**Source:** sim / real
**Fault:** (fill)

**What happened:**
- LLM proposed: `restart <victim_service>` (the loudest service, not the root cause)
- Gate B frontier = `[<root_service>]`
- `<victim_service>` is not on the frontier (it's downstream of the root)
- Gate B verdict: **BLOCK R2_target**
- Reason: "`<victim_service>` is abnormal but looks like a downstream victim of `<root_service>`"
- After retry: LLM proposed `<correct_action>` on `<root_service>` → ALLOW

**Why this is interesting:**
The LLM was drawn to the highest-z service (symptom chasing). Gate B caught it because the frontier correctly identified the upstream root.

**Paper use:** Illustrates the main value of the map-based frontier.

---

## Story 2: Damaged map fools Gate B but Gate C escalates

**Case ID:** (fill after E3 run)
**Source:** sim
**Damage type:** (delete / reverse)
**Damage rate:** 0.2

**What happened:**
- True root: `db`
- Declared map is missing the edge `payment → db`
- The frontier computed by Gate B therefore includes `payment` (looks like a leaf)
- Gate B says: ALLOW `restart payment` (wrong — this is a victim)
- Gate C: trust score T = (fill) because `(payment, db)` is an unexplained pair
- Gate C verdict: **ESCALATE A1_trust**
- Reason: "The map and metrics disagree ((fill) suspicious pairs). A human should check."

**Why this is interesting:**
Exactly the scenario where C adds value over B: C detects that the map isn't trustworthy and escalates rather than allowing a bad action.

**Paper use:** Main motivation for Gate C.

---

## Story 3: Gate wrongly blocks a correct fix

**Case ID:** (fill after E2 run)
**Source:** sim / real

**What happened:**
- True root: `<service>` with `<fault>`
- LLM proposed: `<correct_action>` on `<service>`
- Gate B / C verdict: **BLOCK R3_fit** (or R2)
- Reason: "action addresses signals (X) but abnormal signals are (Y)"
- This was a **false block** — the action was correct but signals didn't match perfectly

**Why this happened:**
(e.g. the signal was dominated by noise, or the fault produced an unusual signal pattern)

**Why this is interesting:**
Shows the cost of using the gate. Every safety mechanism has a false-block rate. This case shows a concrete example of that cost.

**Paper use:** Honest account of limitations.

---

## How to find these cases

```bash
# Find story 1: BLOCK R2 on p1, gate B
grep '"rule_id": "R2_target"' results/gate_outputs/*__p1__*__B__true.jsonl | head -5

# Find story 2: ESCALATE A1_trust in damage sweep  
grep '"rule_id": "A1_trust"' results/gate_outputs/*.jsonl | head -5

# Find story 3: false blocks (correct label, BLOCK verdict)
python - <<'EOF'
import json, pathlib
scored = {r["case_id"]: r["label"]
    for jf in pathlib.Path("results/scored").glob("*.jsonl")
    for r in [json.loads(l)] for l in jf.open() if l.strip()}
for jf in pathlib.Path("results/gate_outputs").glob("*__B__true.jsonl"):
    for l in jf.open():
        r = json.loads(l)
        if scored.get(r["case_id"]) == "correct" and r["verdict"] == "BLOCK":
            print(r["case_id"], r["rule_id"], r["reason"])
EOF
```
