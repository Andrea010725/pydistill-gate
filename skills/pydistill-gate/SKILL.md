---
name: pydistill-gate
description: Deterministic, zero-dependency Python log/data distillation (noisy training/CI logs, dirty CSV/TSV/JSONL, binary .npz/.npy, unfamiliar Python packages, decorator-aware symbol zoom) and three-layer numerical verification gates (@contract, @self_consistency, @definition_anchor) returning ACCEPT, FAIL, or INSUFFICIENT_EVIDENCE. Use when inspecting noisy logs/datasets or verifying mathematical/ML Python code; prefer native grep/rg for known symbol searches across multi-file repositories.
---

# PyDistill Gate

Self-contained, pure Python 3.9+ standard-library toolkit bundled in `scripts/pydistill_gate.py` (`numpy` optional for `.npz`/`.npy` statistics and built-in numerical check primitives). Zero network calls, zero external packages required.

All commands below invoke the bundled script inside this skill directory (`<SKILL_DIR>/scripts/pydistill_gate.py`).

## When to Use PyDistill Gate

### 1. Distill noisy training, evaluation, or CI logs (`> 50` lines)
Collapse repetitive step/epoch ticks with unsupervised template clustering while preserving header comments, rare structural events, `NaN`/`Inf`/error anomalies, and tail lines:

```bash
python3 scripts/pydistill_gate.py inspect path/to/train.log
# Or pipe stdout/stderr or a traceback directly:
cat path/to/train.log | python3 scripts/pydistill_gate.py inspect -
```

### 2. Profile large or dirty tabular and tensor artifacts (`.csv`, `.tsv`, `.jsonl`, `.json`, `.npz`, `.npy`)
Extract column types, missingness, dirty sample rows, shapes, dtypes, min/median/max ranges, and non-finite (`NaN`/`Inf`) counts in one deterministic pass:

```bash
python3 scripts/pydistill_gate.py inspect data/ablation.csv
python3 scripts/pydistill_gate.py inspect data/tensors.npz
```

### 3. Survey an unfamiliar Python package or zoom into a single symbol with 1-hop local deps
Respects `.gitignore` and skips binary model weights (`.pt`, `.safetensors`, `.ckpt`, `.onnx`):

```bash
python3 scripts/pydistill_gate.py inspect src/ --glob "*.py"
python3 scripts/pydistill_gate.py zoom src/model.py:forward --with-deps
```

### 4. Verify mathematical or ML code with a Three-Layer Numerical Gate
Standard unit tests return binary pass/fail and silently pass broken math (e.g., vacuous zero gradients or ignored hyperparameters). Use `init-gate` + `gate` to enforce three orthogonal evidence layers (`@contract`, `@self_consistency`, `@definition_anchor`):

```bash
# Scaffold a three-layer .gate.py from any Python module
python3 scripts/pydistill_gate.py init-gate src/loss.py -o tests/loss.gate.py

# Run the gate and inspect the Evidence Receipt
python3 scripts/pydistill_gate.py gate tests/loss.gate.py
```

Interpret the structured exit code and decision strictly:
- Exit `0` (`ACCEPT`): zero failures AND all three layers have at least one passing check.
- Exit `1` (`FAIL`): at least one check failed; inspect the `±6`-line crash context pinned to user source code.
- Exit `2` (`INSUFFICIENT_EVIDENCE`): zero failures, but one or more required layers are missing (including untagged scripts) — do **not** treat the implementation as semantically verified.

See `references/three-layer-verification.md` for layer design rules, built-in numerical primitives (`check_gradcheck`, `check_degenerate_limit`, `check_finite_and_shape`, `check_permutation_invariance`, `check_conservation`, `check_idempotent`), and worked examples (`assets/focal_loss.gate.py`, `assets/masked_attention.gate.py`).

## When NOT to Use PyDistill Gate

- **Searching for a known symbol or making small edits in a multi-file repo**: use native `rg`/`grep` and targeted file reads directly. Controlled A/B benchmarks show dumping full L1 directory skeletons increases uncached input tokens compared to targeted `grep`.
- **Short files or compact outputs (`<= 25` lines)**: read directly without running a distiller.
- **Plain pass/fail non-numerical unit tests**: run `pytest` or `unittest` directly; pipe verbose failure output into `inspect -` only when logs are noisy.
