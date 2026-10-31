# Remedy Gate

**Guardrails for LLM-Driven Auto-Remediation: A Safety Evaluation**

Project Elective (4 Credits) · IIIT Bangalore · Aug–Dec 2026  
Faculty: Prof. B. Thangaraju · Dept. of CSE

---

## What this is

An honest safety study of the pattern *"LLM proposes, verified gate disposes"*.  
We measure how often an LLM proposes an unsafe remediation action, and how much
a deterministic verification gate reduces that—on real public incident data
(RCAEval) and a tiny synthetic simulator.

**Four research questions**
1. How does an LLM get incidents wrong on real data?
2. Does a gate using metrics + the call-graph catch those mistakes?
3. What happens when the map is wrong — is no map better than a wrong map?
4. Is the map better placed in the LLM's prompt or in the gate?

---

## Quick start

```bash
source .venv/bin/activate
cp .env.example .env  # then fill in GROQ_API_KEY
python scripts/01_download_data.py
python scripts/02_make_splits.py
pytest tests/ -v
```

---

## Repository layout

```
remedy-gate/
├── configs/          # settings, signal patterns, actions, models
├── maps/             # who-calls-whom YAML
├── data/             # NOT in git — downloaded + generated data
├── src/rg/           # all source modules
├── scripts/          # numbered pipeline scripts
├── tests/            # pytest tests
├── results/          # gate outputs, LLM cache, tables, figures
├── notes/            # data notes, related work, decisions
└── paper/            # paper draft
```

---

## Golden rules

1. Never show the answer key to the LLM or any gate.
2. Save every LLM answer to disk — pay once.
3. Fixed random seeds everywhere.
4. Write a test for every rule before the code.
5. 30% dev / 70% test split; report final numbers on test only.
6. Only `src/rg/scoring.py` may read the answer key.

---

## Team

| Member | Role |
|--------|------|
| Member 1 | Testbed & implementation (simulator, gates) |
| Member 2 | Measurement & analysis (real data, scoring, plots) |
| Member 3 | Related work & writing (prompts, paper) |
