"""Unit, integration, and OpenAI submission compliance test suite for PyDistill Gate."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SKILL_ROOT = REPO_ROOT / "skills" / "pydistill-gate"
SCRIPTS_DIR = SKILL_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

try:
    import numpy as np  # type: ignore

    HAS_NUMPY = True
except ImportError:
    np = None  # type: ignore
    HAS_NUMPY = False

try:
    import PIL  # noqa: F401

    HAS_PIL = True
except ImportError:
    HAS_PIL = False

from pydistill_gate import (  # noqa: E402
    EvidenceLayer,
    GateDecision,
    GateSuite,
    __version__,
    check_conservation,
    check_idempotent,
    check_permutation_invariance,
    distill_file,
    distill_log,
    distill_stream,
    distill_with_deps,
    distill_workspace,
    run_gate,
    scaffold_gate,
    zoom_target,
)


class TestDistill(unittest.TestCase):
    def test_unsupervised_log_clustering_and_stream(self) -> None:
        lines = ["# training run metadata"]
        for i in range(1, 401):
            lines.append(f"2026-12-01T12:00:{i % 60:02d}Z worker=0 step={i} loss={2.5 / i:.4f} lr=0.001")
        lines.insert(150, "2026-12-01T12:02:30Z CHECKPOINT saved to ckpt_150.pt")
        lines.insert(260, "2026-12-01T12:04:20Z WARNING grad_norm=NaN detected at layer=3")
        raw = "\n".join(lines)

        res = distill_log(raw, name="train.log")
        self.assertGreater(res.savings_pct, 75.0)
        self.assertIn("x400", res.text)
        self.assertIn("CHECKPOINT saved", res.text)
        self.assertIn("grad_norm=NaN", res.text)

        s_res = distill_stream(raw, name="stdin")
        self.assertIn("x400", s_res.text)
        self.assertIn("grad_norm=NaN", s_res.text)

    def test_csv_python_and_binary_skip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            csv_p = td / "metrics.csv"
            csv_p.write_text("# comment\nx,y,w\n1.0,2.0,1.0\n2.0,N/A,0.5\n3.0,6.0,1.0\n", encoding="utf-8")
            c_res = distill_file(csv_p)
            self.assertIn("missing=1", c_res.text)

            methods = "\n".join(f"    def m{i}(self): return {i}" for i in range(12))
            py_p = td / "mod.py"
            py_p.write_text(
                f"import math\nclass Big:\n{methods}\n\ndef foo(x: float) -> float:\n    raise NotImplementedError\n",
                encoding="utf-8",
            )
            p_res = distill_file(py_p)
            self.assertIn("[STUB]", p_res.text)
            self.assertIn("(+2 more)", p_res.text)
            self.assertEqual(p_res.metadata.get("stubs"), ["foo"])

            ckpt_p = td / "weights.pt"
            ckpt_p.write_bytes(b"\x80\x04\x95\x00\x00\x00\x00\x00\x00\x00" * 64)
            b_res = distill_file(ckpt_p)
            self.assertIn("BINARY weights.pt", b_res.text)
            self.assertTrue(b_res.metadata.get("binary"))

            ws_res = distill_workspace(td)
            self.assertEqual(ws_res.metadata.get("files"), 3)

    @unittest.skipUnless(HAS_NUMPY, "numpy not installed")
    def test_npz_profiling(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            npz_p = Path(tmp) / "arr.npz"
            np.savez(npz_p, a=np.array([1.0, np.nan, 3.0]), b=np.arange(6).reshape(2, 3))
            n_res = distill_file(npz_p)
            self.assertIn("non_finite=1", n_res.text)
            self.assertIn("shape=(2, 3)", n_res.text)

    def test_workspace_gitignore_glob_and_zoom_with_deps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            (td / ".gitignore").write_text("outputs/\n*.tmp\n", encoding="utf-8")
            (td / "outputs").mkdir()
            (td / "outputs" / "huge.log").write_text("ignored\n" * 100, encoding="utf-8")
            (td / "scratch.tmp").write_text("ignored\n", encoding="utf-8")
            (td / "helper_math.py").write_text(
                "def safe_div(a: float, b: float) -> float:\n    '''Return a/b safely.'''\n    return a / b if b else 0.0\n",
                encoding="utf-8",
            )
            main_p = td / "pipeline.py"
            main_p.write_text(
                "from helper_math import safe_div\n\n"
                "def tag(fn):\n    return fn\n\n"
                "@tag\n"
                "def ratio(x: float, y: float) -> float:\n    return safe_div(x, y)\n",
                encoding="utf-8",
            )

            ws = distill_workspace(td, pattern="*.py")
            self.assertEqual(ws.metadata.get("files"), 2)
            self.assertNotIn("huge.log", ws.text)

            z = zoom_target(main_p, symbol="ratio", context_lines=0, with_deps=True)
            self.assertIn("@tag", z.text)
            self.assertIn("helper_math.py", z.text)
            self.assertEqual(z.metadata.get("deps"), ["helper_math.py"])

            ctx = distill_with_deps(main_p)
            self.assertIn("helper_math.py", ctx.text)


class TestEvidenceGate(unittest.TestCase):
    @unittest.skipUnless(HAS_NUMPY, "numpy not installed")
    def test_bundled_example_gates_accept(self) -> None:
        r_focal = run_gate(SKILL_ROOT / "assets" / "focal_loss.gate.py")
        self.assertEqual(r_focal.decision, GateDecision.ACCEPT, msg=r_focal.render())
        self.assertEqual(r_focal.missing_layers, [])

        r_attn = run_gate(SKILL_ROOT / "assets" / "masked_attention.gate.py")
        self.assertEqual(r_attn.decision, GateDecision.ACCEPT, msg=r_attn.render())
        self.assertEqual(r_attn.missing_layers, [])

    @unittest.skipUnless(HAS_NUMPY, "numpy not installed")
    def test_three_layer_gate_catches_vacuous_and_plain_ce(self) -> None:
        gate_src = (SKILL_ROOT / "assets" / "focal_loss.gate.py").read_text(encoding="utf-8")

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            gate_p = td / "focal_loss.gate.py"
            gate_p.write_text(gate_src, encoding="utf-8")

            # Vacuous zero loss passes contract + gradcheck, caught by definition_anchor
            (td / "focal_loss.py").write_text(
                "import numpy as np\n"
                "def multiclass_focal_loss_and_grad(logits, targets, gamma=2.0):\n"
                "    return 0.0, np.zeros_like(logits, dtype=np.float64)\n",
                encoding="utf-8",
            )
            r1 = run_gate(gate_p, cwd=td)
            self.assertEqual(r1.decision, GateDecision.FAIL)
            ls1 = r1.layer_summary()
            self.assertTrue(ls1[EvidenceLayer.CONTRACT].startswith("PASS"))
            self.assertTrue(ls1[EvidenceLayer.SELF_CONSISTENCY].startswith("PASS"))
            self.assertTrue(ls1[EvidenceLayer.DEFINITION_ANCHOR].startswith("FAIL"))

    def test_untagged_and_non_py_gate_behavior(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            plain = td / "verify.py"
            plain.write_text("assert 1 + 1 == 2\n", encoding="utf-8")
            receipt = run_gate(plain, cwd=td)
            self.assertEqual(receipt.mode, "plain_script")
            self.assertEqual(receipt.decision, GateDecision.INSUFFICIENT_EVIDENCE)
            self.assertEqual(len(receipt.missing_layers), 3)

            bad_ext = td / "verify.sh"
            bad_ext.write_text("echo hi\n", encoding="utf-8")
            r_bad = run_gate(bad_ext, cwd=td)
            self.assertEqual(r_bad.decision, GateDecision.FAIL)
            self.assertIn("must be a .py file", r_bad.reason)

    def test_scaffold_gate_cross_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            src_dir = td / "src"
            src_dir.mkdir()
            loss_py = src_dir / "loss.py"
            loss_py.write_text("def sq(x: int) -> int:\n    return x * x\n", encoding="utf-8")
            tests_gate = td / "tests" / "loss.gate.py"

            code = scaffold_gate(loss_py, output_file=tests_gate)
            ast.parse(code)
            self.assertIn("from pydistill_gate import", code)
            self.assertIn("../src", code)

            tests_gate.parent.mkdir(parents=True, exist_ok=True)
            filled = (
                code.replace('raise NotImplementedError("Fill in @contract check for sq")', 'assert isinstance(sq(2), int); return "ok"')
                .replace('raise NotImplementedError("Fill in @self_consistency check for sq")', 'assert sq(-3) == sq(3); return "ok"')
                .replace('raise NotImplementedError("Fill in @definition_anchor check for sq")', 'assert sq(4) == 16; return "ok"')
            )
            tests_gate.write_text(filled, encoding="utf-8")

            rec = run_gate(tests_gate)
            self.assertEqual(rec.decision, GateDecision.ACCEPT, msg=rec.render())

    @unittest.skipUnless(HAS_NUMPY, "numpy not installed")
    def test_programmatic_gate_suite_and_math_primitives(self) -> None:
        suite = GateSuite(name="math_suite")
        suite.add(EvidenceLayer.CONTRACT, lambda: "ok", name="c1")
        suite.add(
            EvidenceLayer.SELF_CONSISTENCY,
            lambda: check_permutation_invariance(np.sum, np.array([1.0, 2.0, 3.0])),
            name="perm",
        )
        suite.add(
            EvidenceLayer.SELF_CONSISTENCY,
            lambda: check_idempotent(lambda x: np.clip(x, 0.0, 1.0), np.array([-2.0, 0.5, 3.0])),
            name="idem",
        )
        suite.add(
            EvidenceLayer.SELF_CONSISTENCY,
            lambda: check_conservation(lambda x: x[::-1], np.array([1.0, 2.0, 3.0]), np.sum),
            name="cons",
        )
        suite.add(EvidenceLayer.DEFINITION_ANCHOR, lambda: "anchor ok", name="a1")
        rec = suite.run()
        self.assertEqual(rec.decision, GateDecision.ACCEPT)


class TestCLIAndCompliance(unittest.TestCase):
    def test_cli_subcommands_and_stdin_pipe(self) -> None:
        script = SCRIPTS_DIR / "pydistill_gate.py"

        p_ver = subprocess.run([sys.executable, str(script), "--version"], capture_output=True, text=True, timeout=10)
        self.assertEqual(p_ver.returncode, 0)
        self.assertIn(__version__, p_ver.stdout)

        log_text = (SKILL_ROOT / "assets" / "sample_train.log").read_text(encoding="utf-8")
        p_stdin = subprocess.run(
            [sys.executable, str(script), "inspect", "-"],
            input=log_text,
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(p_stdin.returncode, 0, msg=p_stdin.stderr)
        self.assertIn("val_loss=NaN", p_stdin.stdout)
        self.assertIn("-91.", p_stdin.stdout)

        # Ensure disallowed subcommands (run-cmd, mcp, hook-gate) do not exist
        for removed in ("run-cmd", "mcp", "hook-gate"):
            p_rem = subprocess.run([sys.executable, str(script), removed], capture_output=True, text=True, timeout=10)
            self.assertNotEqual(p_rem.returncode, 0)

    @unittest.skipUnless(HAS_PIL, "Pillow not installed (needed only for OpenAI image asset validation)")
    def test_openai_compliance_validator_and_zip_packager(self) -> None:
        p = subprocess.run(
            [sys.executable, str(REPO_ROOT / "submission" / "build_and_validate.py")],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(p.returncode, 0, msg=p.stdout + "\n" + p.stderr)
        self.assertIn("VALIDATION PASSED: 0 errors, 0 warnings", p.stdout)
        zip_path = REPO_ROOT / "dist" / f"pydistill-gate-{__version__}.zip"
        self.assertTrue(zip_path.exists())

        manifest = json.loads((REPO_ROOT / "plugin.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["name"], "pydistill-gate")
        self.assertNotIn("mcpServers", manifest)


if __name__ == "__main__":
    unittest.main()
