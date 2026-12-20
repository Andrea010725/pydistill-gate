#!/usr/bin/env python3
"""PyDistill Gate CLI & authoring API (`inspect | zoom | init-gate | gate`).

Self-contained pure Python 3.9+ standard library (`numpy` optional).
Zero network calls, zero telemetry, no arbitrary shell command execution.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

__version__ = "1.0.0"

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from distill import (  # noqa: E402
    DistillResult,
    classify_error,
    distill_csv,
    distill_error,
    distill_file,
    distill_json_file,
    distill_log,
    distill_npz,
    distill_python,
    distill_stream,
    distill_with_deps,
    distill_workspace,
    error_signature,
    estimate_tokens,
    zoom_target,
)
from gate import (  # noqa: E402
    ALL_LAYERS,
    CheckResult,
    CheckStatus,
    EvidenceLayer,
    EvidenceReceipt,
    GateDecision,
    GateSuite,
    check_conservation,
    check_degenerate_limit,
    check_finite_and_shape,
    check_gradcheck,
    check_idempotent,
    check_permutation_invariance,
    contract,
    definition_anchor,
    run_gate,
    scaffold_gate,
    self_consistency,
)

__all__ = [
    "__version__",
    "ALL_LAYERS",
    "CheckResult",
    "CheckStatus",
    "DistillResult",
    "EvidenceLayer",
    "EvidenceReceipt",
    "GateDecision",
    "GateSuite",
    "check_conservation",
    "check_degenerate_limit",
    "check_finite_and_shape",
    "check_gradcheck",
    "check_idempotent",
    "check_permutation_invariance",
    "classify_error",
    "contract",
    "definition_anchor",
    "distill_csv",
    "distill_error",
    "distill_file",
    "distill_json_file",
    "distill_log",
    "distill_npz",
    "distill_python",
    "distill_stream",
    "distill_with_deps",
    "distill_workspace",
    "error_signature",
    "estimate_tokens",
    "run_gate",
    "scaffold_gate",
    "self_consistency",
    "zoom_target",
]


def _cmd_inspect(args: argparse.Namespace) -> int:
    if args.path == "-":
        raw = sys.stdin.read()
        workdir = Path(args.cwd).resolve() if args.cwd else Path.cwd()
        res = distill_stream(raw, name="stdin", workdir=workdir)
    else:
        target = Path(args.path)
        if not target.exists():
            print(f"Error: path not found: {target}", file=sys.stderr)
            return 1
        res = distill_workspace(
            target,
            max_files=args.max_files,
            pattern=args.glob or None,
            respect_gitignore=not args.no_gitignore,
        )
    if args.json:
        print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
        return 0
    print(res.format_header("inspect"))
    print(res.text)
    return 0


def _cmd_zoom(args: argparse.Namespace) -> int:
    raw = args.target
    symbol: Optional[str] = args.symbol or None
    if ":" in raw and not Path(raw).exists():
        file_part, sym_part = raw.rsplit(":", 1)
        target = Path(file_part)
        symbol = symbol or sym_part
    else:
        target = Path(raw)
    if not target.exists():
        print(f"Error: file not found: {target}", file=sys.stderr)
        return 1
    try:
        res = zoom_target(target, symbol=symbol, context_lines=args.context, with_deps=args.with_deps)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
        return 0
    print(res.format_header("zoom"))
    print(res.text)
    return 0


def _cmd_init_gate(args: argparse.Namespace) -> int:
    target = Path(args.target)
    if not target.exists() or not target.is_file():
        print(f"Error: Python file not found: {target}", file=sys.stderr)
        return 1
    out_path = Path(args.output) if args.output else None
    try:
        template = scaffold_gate(target, output_file=out_path)
    except SyntaxError as exc:
        print(f"Error: failed to parse {target}: {exc}", file=sys.stderr)
        return 1
    if out_path is not None:
        if out_path.exists() and not args.force:
            print(f"Error: {out_path} already exists (pass --force to overwrite)", file=sys.stderr)
            return 1
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(template, encoding="utf-8")
        print(f"Wrote three-layer gate scaffold to {out_path}")
        return 0
    print(template, end="")
    return 0


def _cmd_gate(args: argparse.Namespace) -> int:
    gate_path = Path(args.gate_file)
    cwd = Path(args.cwd).resolve() if args.cwd else None
    receipt = run_gate(gate_path, cwd=cwd, timeout=args.timeout)
    if args.json:
        print(json.dumps(receipt.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(receipt.render())
    if receipt.decision == GateDecision.ACCEPT:
        return 0
    if receipt.decision == GateDecision.INSUFFICIENT_EVIDENCE:
        return 2
    return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pydistill_gate.py",
        description="PyDistill Gate: deterministic Python log/data distillation and three-layer numerical verification.",
    )
    parser.add_argument("--version", action="version", version=f"pydistill-gate {__version__}")
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_ins = sub.add_parser("inspect", help="Distill a log, CSV/JSON/NPZ file, Python directory, or stdin ('-').")
    p_ins.add_argument("path", help="Target file/directory path, or '-' to read stdin.")
    p_ins.add_argument("--glob", default="", help="Optional glob filter when inspecting a directory (e.g. '*.py').")
    p_ins.add_argument("--max-files", type=int, default=25, help="Max files when inspecting a directory (default: 25).")
    p_ins.add_argument("--no-gitignore", action="store_true", help="Do not filter directory scans using .gitignore.")
    p_ins.add_argument("--cwd", default="", help="Optional working directory for pinning traceback lines from stdin.")
    p_ins.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_ins.set_defaults(func=_cmd_inspect)

    p_zoom = sub.add_parser("zoom", help="Expand a single Python function/class (decorator-aware) or line range.")
    p_zoom.add_argument("target", help="File path or 'path/to/file.py:symbol' (or 'path/to/file.py:40-80').")
    p_zoom.add_argument("symbol", nargs="?", default="", help="Optional symbol name or 'start-end' line range.")
    p_zoom.add_argument("-C", "--context", type=int, default=2, help="Extra context lines around the target (default: 2).")
    p_zoom.add_argument("--with-deps", action="store_true", help="Append L1 skeletons of 1-hop local imports.")
    p_zoom.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_zoom.set_defaults(func=_cmd_zoom)

    p_init = sub.add_parser("init-gate", help="Scaffold a three-layer .gate.py template from a Python module.")
    p_init.add_argument("target", help="Target Python module path (e.g. src/loss.py).")
    p_init.add_argument("-o", "--output", default="", help="Output .gate.py file path (prints to stdout if omitted).")
    p_init.add_argument("-f", "--force", action="store_true", help="Overwrite output file if it already exists.")
    p_init.set_defaults(func=_cmd_init_gate)

    p_gate = sub.add_parser("gate", help="Run a three-layer .gate.py script and emit an Evidence Receipt.")
    p_gate.add_argument("gate_file", help="Path to a .gate.py verification script.")
    p_gate.add_argument("--cwd", default="", help="Optional working directory.")
    p_gate.add_argument("--timeout", type=int, default=25, help="Timeout in seconds (default: 25).")
    p_gate.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_gate.set_defaults(func=_cmd_gate)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
