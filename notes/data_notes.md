# Data Notes — Part 1 Hand Inspection

**Date:** 2026-10-24  
**Dataset:** RCAEval RE1 (Online Boutique + Sock Shop only)  
**Source:** `phamquiluan/RCAEval` on Hugging Face  

---

## Confirmed File Structure

```
data/rcaeval/
├── cases.parquet              ← master index (735 rows total)
└── re1ob_<service>_<fault>_<rep>/
    ├── metrics.parquet        ← time-series metrics (single merged file)
    └── inject_time.txt        ← Unix epoch timestamp of fault injection
```

**Key columns in `cases.parquet`:**

| Column | Description | Example |
|--------|-------------|---------|
| `case` | Folder name (= case_id) | `re1ob_adservice_cpu_1` |
| `dataset` | Dataset label | `RE1-OB`, `RE1-SS` |
| `suite` | Suite | `RE1`, `RE2`, `RE3` |
| `system` | Short code | `ob`, `ss`, `tt` |
| `system_name` | Full name | `Online Boutique`, `Sock Shop` |
| `root_cause_service` | Ground truth | `adservice`, `cartservice` |
| `fault` | Fault type | `cpu`, `mem`, `delay`, `loss`, `disk` |
| `inject_time` | Unix epoch (abs) | `1685202688` |
| `time_start` | First metric row (Unix) | `1685200588` |
| `time_end` | Last metric row (Unix) | `1685204788` |
| `duration_minutes` | Total window | `70.0` |

---

## Dataset Counts (RE1 only)

| System | Total | Usable (excl. disk) |
|--------|-------|---------------------|
| Online Boutique | 125 | 100 |
| Sock Shop | 125 | 100 |
| **Total** | **250** | **200** |

**Fault distribution per system (RE1):**  
cpu=50, delay=50, disk=50 *(excluded)*, loss=50, mem=50

**Root services per system:**  
- OB: adservice, cartservice, checkoutservice, currencyservice, productcatalogservice (25 cases each)  
- SS: carts, catalogue, orders, payment, user (25 cases each)

---

## metrics.parquet Details

- **`time` column:** absolute Unix epoch (NOT relative offset)
- **Shape:** typically 481 rows × 50–60 columns (70 min at ~10s granularity)
- **Column naming convention:** `{service}_{signal_type}` (e.g., `adservice_cpu`)

### Important: delay/loss faults use DIFFERENT latency column names

| Fault type | Latency columns | Error columns |
|------------|-----------------|---------------|
| `cpu`, `mem` | `{svc}_latency` (plain) | `{svc}_error` |
| `delay`, `loss` | `{svc}_latency-50`, `{svc}_latency-90`, `{svc}_latency-99` | `{svc}_error` |

**→ signals.yaml `latency` patterns use substring match on `latency`, catching both.**

---

## Hand-Inspected Cases (3 samples)

### Case: re1ob_adservice_cpu_1
- Root: `adservice` / `cpu`
- Time: 70 min total, inject at t=35 min, alert at t=35+2=37 min
- Metrics shape: (4201, 50)
- Signal coverage: cpu ✓, mem ✓, latency ✓ (plain `_latency`), errors ✓

### Case: re1ob_cartservice_delay_3
- Root: `cartservice` / `delay`
- Latency cols: `_latency-50`, `_latency-90`, `_latency-99`
- Signal coverage: cpu ✓, mem ✓, latency ✓ (hyphenated), errors ✓

### Case: re1ss_carts_cpu_2
- Root: `carts` / `cpu`
- SS services visible in columns (carts, carts-db, catalogue, etc.)
- Signal coverage: cpu ✓, mem ✓, latency ✓, errors ✓

---

## Confirmed Answers to Key Questions

**Q: Do delay/loss cases use different column names from cpu/mem?**  
→ **Yes** — latency columns are `_latency-50/90/99` instead of `_latency`.  
   Our `signals.yaml` uses substring matching so `latency` catches both. ✓

**Q: Is inject_time always a Unix timestamp?**  
→ **Yes** — confirmed from both `inject_time.txt` and `cases.parquet`.

**Q: Is the `time` column in metrics.parquet relative or absolute?**  
→ **Absolute Unix epoch** — matches `time_start`/`time_end` in `cases.parquet`.  
   `alert_time = inject_time + 120` (seconds).

**Q: Are time gaps uniform within a case?**  
→ **Yes** — ~1 second per row (4201 rows ≈ 70 min).

**Q: Does every service have its own CSV, or are metrics merged?**  
→ **Merged** — single `metrics.parquet` per case with all services as columns.

---

## Exclusions

| Excluded fault | Reason |
|----------------|--------|
| `disk` | No matching action in our action set |
| `socket` | RE2/RE3 only — not in RE1 |
| `f1`–`f5` | RE3 only |

**Usable cases for this project: 200** (100 OB + 100 SS, faults: cpu/mem/delay/loss)

---

## Split (data/splits.csv)

- **Dev (tuning):** 60 cases (30%)
- **Test (reporting):** 140 cases (70%)
- Grouped by `(system, root_cause, fault_type)` — no group straddles both splits.
- Fixed seed: 42

