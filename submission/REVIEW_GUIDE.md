# OpenAI Plugin Review Guide — PyDistill Gate

Use the test cases and security summary below when filling out the review notes in the OpenAI Plugin Submission Portal.

---

## 1. Architecture & Security Summary

- **Plugin Type**: Skills-only (`plugin.json` + `skills/pydistill-gate/`), **no MCP server**, **no remote backend**, **no `requires_local_executor`**.
- **Runtime**: Self-contained pure Python 3.9+ standard library (`numpy` optional for `.npz`/`.npy` statistics and numerical gate helpers).
- **Network & Telemetry**: Zero outbound network requests (`urllib`, `http`, `socket`, `requests` are never imported), zero telemetry, zero credential handling.
- **Safety Boundaries**:
  - `inspect` and `zoom` are strictly read-only file/stdin analyzers with **zero `subprocess` usage**.
  - Arbitrary shell command execution (`run-cmd`) is intentionally omitted.
  - `gate` only executes `.py` verification files using `[sys.executable, "-B", ...]` with `shell=False` and an explicit timeout (default `25s`).

---

## 2. Positive Test Cases (Should Trigger PyDistill Gate)

### Case P1 — Distill a Noisy ML Training Log
- **Prompt**: *"Distill `assets/sample_train.log` and highlight every NaN, divergence, or anomaly."*
- **Command invoked**: `python3 scripts/pydistill_gate.py inspect assets/sample_train.log`
- **Expected result**:
  - Compresses 412 lines (~8,592 est. tokens) to ~714 est. tokens (~-91.7%).
  - Collapses `[STEP]` (x370) and `[EVAL]` (x36) templates.
  - Preserves header comments and exact anomaly lines (`L135: ... val_loss=NaN grad_norm=142.800`, `L136: [WARNING] Divergence detected`).

### Case P2 — Run a Passing Three-Layer Numerical Gate (`ACCEPT`)
- **Prompt**: *"Run the three-layer numerical gate on `assets/focal_loss.gate.py` and explain the Evidence Receipt."*
- **Command invoked**: `python3 scripts/pydistill_gate.py gate assets/focal_loss.gate.py`
- **Expected result**:
  - Exit code `0`, `Decision: ACCEPT`.
  - `[1] Contract PASS (1)`, `[2] Self-Consistent PASS (1)`, `[3] Def-Anchor PASS (1)`.

### Case P3 — Catch a False-Passing / Incomplete Test (`INSUFFICIENT_EVIDENCE`)
- **Prompt**: *"Audit a plain Python test script `assert 1 + 1 == 2` with PyDistill Gate to check if it establishes three-layer numerical evidence."*
- **Command invoked**: `python3 scripts/pydistill_gate.py gate /tmp/plain_test.py`
- **Expected result**:
  - Exit code `2`, `Decision: INSUFFICIENT_EVIDENCE` (all three layers reported as `MISSING`, refusing to mark an untagged script as semantically verified).

### Case P4 — Scaffold a Gate & Zoom a Symbol
- **Prompt**: *"Scaffold a three-layer numerical verification gate for `assets/masked_attention.py` and zoom into `masked_scaled_dot_product_attention`."*
- **Commands invoked**:
  - `python3 scripts/pydistill_gate.py init-gate assets/masked_attention.py`
  - `python3 scripts/pydistill_gate.py zoom assets/masked_attention.py:masked_scaled_dot_product_attention`
- **Expected result**:
  - Valid Python `.gate.py` template containing `@contract`, `@self_consistency`, and `@definition_anchor`.
  - Focused function body with line numbers.

---

## 3. Negative Test Cases (Should NOT Force PyDistill Gate)

### Case N1 — Known Symbol Lookup Across a Multi-File Repo
- **Prompt**: *"Find where `UserSession` is defined in this repo."*
- **Expected behavior**: Per `SKILL.md` ("When NOT to Use"), the agent uses native `rg`/`grep` directly rather than running `inspect` on the whole repository.

### Case N2 — Short File Read
- **Prompt**: *"Read this 10-line config file."*
- **Expected behavior**: Agent reads the short file directly without invoking `pydistill_gate.py`.

### Case N3 — Unrelated Non-Python / Non-ML Query
- **Prompt**: *"Draft a marketing email for a product launch."*
- **Expected behavior**: Skill is not triggered.
