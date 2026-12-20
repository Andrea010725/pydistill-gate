# Three-Layer Numerical Verification Reference

Standard unit tests return binary pass/fail, which allows incomplete suites to pass mathematically broken ML code silently. **PyDistill Gate** enforces orthogonal evidence across three layers and produces a three-valued decision:

- **`ACCEPT`** (exit `0`): zero failures AND every required layer has at least one passing check.
- **`FAIL`** (exit `1`): at least one check failed, returning `±6`-line crash context pinned to user code.
- **`INSUFFICIENT_EVIDENCE`** (exit `2`): zero failures, but one or more required layers are missing (including plain untagged test scripts).

---

## The Three Evidence Layers

### Layer 1: `@contract` — Shapes, Dtypes, and Extreme/Boundary Stability
Verifies that outputs have valid shapes/dtypes and stay finite under adversarial or boundary inputs:
- Extreme logits (`±1e3`, `±1e4`) to catch softmax/log-exp overflow
- Saturated probabilities (`p_t -> 1.0`, `1 - p_t -> 0.0`) with fractional powers (`gamma = 0.5`) to catch `0**(-0.5) * 0 = NaN`
- All-masked attention rows (must output zeros, never `NaN`)
- Zero-length, single-element, or constant tensors

### Layer 2: `@self_consistency` — Internal Mathematical Invariants
Verifies properties the implementation must satisfy internally without needing a closed-form label:
- **`check_gradcheck(fn, x, ...)`**: central finite-difference gradient check vs analytic gradient
- **`check_permutation_invariance(fn, x, axis=0)`**: invariance under row/KV/batch permutation
- **`check_conservation(fn, x, invariant_fn)`**: preserved norm, probability simplex sum (`sum == 1`), or mass conservation
- **`check_idempotent(fn, x)`**: projection/clipping/normalization idempotence (`f(f(x)) == f(x)`)

### Layer 3: `@definition_anchor` — Independent Semantic Grounding
Catches vacuous or semantically wrong implementations that still pass Layers 1 & 2 (for example, returning `loss = 0, grad = 0` passes both `@contract` and `check_gradcheck`, and plain cross-entropy passes `gamma = 0` but fails `gamma = 2`):
- **`check_degenerate_limit(fn, ref_fn, ...)`**: special-case limit matching an independent reference (e.g., Focal Loss at `gamma = 0` equals Cross-Entropy; single unmasked attention key copies that value vector)
- **Analytical closed-form point**: hand-derived exact scalar at a simple point (e.g., uniform logits `z = 0` -> `-(1 - 1/K)^gamma * log(1/K)`, or `d_k = 4` scaling check)

---

## Worked Examples Bundled in `assets/`

1. **`assets/focal_loss.py` + `assets/focal_loss.gate.py`**:
   Catches vacuous zero loss/grad, plain cross-entropy ignoring `gamma`, and `0**(-0.5) * 0 = NaN` on saturated logits at `gamma = 0.5`.
2. **`assets/masked_attention.py` + `assets/masked_attention.gate.py`**:
   Catches missing `1 / sqrt(d_k)` scaling, softmax overflow at `±1e3`, `NaN` on all-masked rows, and inverted mask polarity.

Run either example directly:
```bash
python3 scripts/pydistill_gate.py gate assets/focal_loss.gate.py
python3 scripts/pydistill_gate.py gate assets/masked_attention.gate.py
```
