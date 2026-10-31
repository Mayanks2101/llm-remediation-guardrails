# Related Work Notes — Part 1

**Task:** Read the introductions of both papers and confirm neither runs the
damaged-map test on IT-operations data. If one does, flag it immediately.

---

## Paper 1: CIVeX (2026)

**Full title:** *CIVeX: Causal Intervention Verification for Language Agents*  
**Date:** May 9, 2026 · arXiv  
**Venue:** General AI agents / tool-using LLMs

### What they do
1. Address the gap that *action validity* (schema/policy checks) ≠ *causal effect*:
   a valid tool call can still be the wrong intervention in a confounded system.
2. Introduce CIVeX, a causal intervention verifier that maps proposed actions
   to structural causal queries over a committed **action–state causal graph**,
   checks identifiability, and returns one of four verdicts:
   `EXECUTE`, `REJECT`, `EXPERIMENT`, or `ABSTAIN`.
3. Require a "causal certificate" (identification argument + lower confidence
   bound + provenance + risk limits) before any execution is allowed.
4. Evaluate on Causal-ToolBench (1,890 instances, 7 seeds): zero false executions
   under moderate confounding; 84.9% accuracy under adversarial confounding.
5. Show that a chain-of-thought LLM verifier (Claude Opus/Sonnet) cuts false
   execution by an order of magnitude over a terse baseline but still falls short
   of CIVeX's utility under adversarial conditions.

### What we do differently
- **Domain:** CIVeX is domain-agnostic (generic tool-using agents, Causal-ToolBench).
  We narrow to **IT operations** and real public incident data (RCAEval RE1).
- **Graph source:** CIVeX assumes the action–state causal graph is correct.
  Our **central experiment** is deliberately damaging the call-graph (delete /
  add / reverse arrows) and measuring how much gate safety degrades — the
  *broken-map test*. CIVeX does not run this experiment.
- **Setting:** We use live metric time-series (CPU, latency, errors) and a
  deterministic metric-based gate, not causal identifiability certificates.
- **Remediation actions:** Our gate checks whether the LLM's chosen *target service*
  is the actual root cause, not just whether the action schema is valid.

**Confirmed:** CIVeX does NOT run the damaged-map test on IT-operations data. ✓

---

## Paper 2: "Who Verifies the Graph?" (Sep 30, 2026)

**Full title:** *Who Verifies the Graph? Misspecification Attacks on Causal Action
Verification for Language Agents*  
**Author:** Fabio Rovai (The Tesseract Academy)  
**arXiv ID:** arXiv:2609.40027 · Accepted NeurIPS 2026

### What they do
1. Red-team evaluation of causal action verifiers (CIVeX and similar) for
   LLM agents that make state-changing tool/API calls.
2. Show that safety certificates issued by a causal verifier can **still pass**
   even when the underlying action–state graph is fundamentally misspecified
   (wrong edges, missing edges, reversed edges).
3. Demonstrate that graph misspecification allows harmful, unverified executions
   to slip through — "the verifier trusts the graph, but who verifies the graph?"
4. Focus on adversarial / accidental misspecification in generic agentic workflows
   (cloud MLOps, automated pipeline agents, etc.).
5. Results show that even a small fraction of wrong edges can collapse the
   zero-false-execution guarantee of CIVeX.

### What we do differently
- **Domain:** Rovai's paper targets generic agentic workflows (no IT-ops focus,
  no real incident datasets). We use **real IT-operations data** (RCAEval RE1,
  Online Boutique + Sock Shop, 200 real incidents).
- **Graph type:** They use an action–state causal graph for general tool calls.
  We use a **microservice call-graph** (who calls whom), which is the specific
  artifact that SRE teams maintain and that becomes stale in practice.
- **Metric-based gate:** Our gate uses live metric anomaly detection, not causal
  certificates — a simpler, operationally deployable mechanism.
- **Quantitative curve:** We plot "unsafe-fix rate vs % wrong arrows" for Gates
  B0, B, and C — giving a practical crossover point SREs can use to decide
  *when* a stale map is worse than no map at all. Rovai shows the vulnerability
  exists; we measure the operational severity on real incident data.
- **Broken-map test on IT-ops data:** Neither CIVeX nor Rovai's paper runs the
  damaged-map experiment on RCAEval or any real IT incident dataset. We do.

**Confirmed:** "Who Verifies the Graph?" does NOT run the damaged-map test on
IT-operations data. ✓

---

## Summary: Our Novelty Gap

Both related papers work on **generic agentic workflows** using **causal graphs**.
Neither:
- Uses real IT-operations incident data (RCAEval)
- Employs a metric-anomaly-based gate (our Gate B/C approach)
- Quantifies the "unsafe rate vs % map damage" curve on operational data
- Tests the crossover point: when is a wrong map worse than no map?

These are exactly our contributions. The claim is valid and defensible.

---

*Notes completed: 2026-10-24. Confirmed: proceed with the project as planned.*
