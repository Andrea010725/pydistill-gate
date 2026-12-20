# PyDistill Gate (`pydistill-gate`)

**Zero-dependency OpenAI Agent Plugin (Skills-only) for deterministic ML log/data distillation and three-layer numerical verification gates.**

- **Pure Python 3.9+ standard library** (`numpy` optional for `.npz`/`.npy` profiling and built-in numerical check primitives).
- **Zero network calls · Zero telemetry · Zero arbitrary shell execution.**
- **Self-contained Skills-only packaging** compliant with the OpenAI Agent Plugins specification (`plugin.json` + `skills/pydistill-gate/`).

---

## Core Capabilities

1. **Selective Context Distillation (`inspect`, `zoom`)**
   - Unsupervised template clustering for verbose training / evaluation / CI logs while preserving header comments, rare structural transitions, and `NaN`/`Inf`/error anomalies.
   - Schema, missingness, dirty-row, and range profiling for `.csv`, `.tsv`, `.json`, `.jsonl`, `.npz`, and `.npy`.
   - `.gitignore`-aware Python AST skeletons and decorator-aware single-symbol zoom (`--with-deps`).
2. **Three-Layer Numerical Verification Gates (`init-gate`, `gate`)**
   - Prevents false-passing math and ML tests by enforcing orthogonal evidence across `@contract`, `@self_consistency`, and `@definition_anchor`.
   - Returns structured three-valued Evidence Receipts: `ACCEPT` (exit `0`), `FAIL` (exit `1`, with `±6`-line crash context), or `INSUFFICIENT_EVIDENCE` (exit `2`).

---

## Quick Usage

```bash
# Distill a 412-line training log (~-91.7% est. tokens, preserves NaN divergence)
python3 skills/pydistill-gate/scripts/pydistill_gate.py inspect skills/pydistill-gate/assets/sample_train.log

# Pipe any stdout/stderr or traceback via stdin
cat skills/pydistill-gate/assets/sample_train.log | python3 skills/pydistill-gate/scripts/pydistill_gate.py inspect -

# Run bundled three-layer numerical verification gates
python3 skills/pydistill-gate/scripts/pydistill_gate.py gate skills/pydistill-gate/assets/focal_loss.gate.py
python3 skills/pydistill-gate/scripts/pydistill_gate.py gate skills/pydistill-gate/assets/masked_attention.gate.py

# Scaffold a new three-layer gate from any Python module
python3 skills/pydistill-gate/scripts/pydistill_gate.py init-gate path/to/loss.py -o tests/loss.gate.py
```

---

## Validate & Package for OpenAI Submission

```bash
# Run full unit test suite
python3 -m unittest discover -s tests -v

# Validate OpenAI compliance and build clean ZIP archive in dist/
python3 submission/build_and_validate.py
```

See [`submission/CHECKLIST.md`](submission/CHECKLIST.md) and [`submission/REVIEW_GUIDE.md`](submission/REVIEW_GUIDE.md) for the full OpenAI Plugin Directory upload procedure.

Licensed under the [MIT License](LICENSE).
