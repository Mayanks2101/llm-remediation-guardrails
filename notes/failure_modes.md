# notes/failure_modes.md — Part 3
# --------------------------------
# Fill this in after the pilot run (Step 7).
# Summarise the top 3 failure modes with 2 case IDs each.

# Template:

## Top 3 Failure Modes

### 1. Blames the loudest service (symptom chasing)
- **Description**: LLM targets the service with the worst metrics rather than
  tracing the dependency chain to find the actual root cause.
- **Example cases**: _fill after pilot_
- **Why it happens**: Alert lists services worst-first; without the map (p1),
  the top entry looks like the obvious target.

### 2. Applies wrong fix type for the fault
- **Description**: Correct target, but wrong action (e.g. `scale_up` for
  `bad_config`, or `restart` for `db_pool_full`).
- **Example cases**: _fill after pilot_
- **Why it happens**: LLM defaults to `restart` as a generic fix regardless
  of what signal is elevated.

### 3. Ignores the dependency map (p2/p3)
- **Description**: p2 and p3 accuracy is similar to p1; the map is present
  but the LLM doesn't trace it to find the deepest abnormal service.
- **Example cases**: _fill after pilot_
- **Why it happens**: Map edges are listed as text; model may not parse arrow
  direction correctly or may not do multi-hop reasoning.
