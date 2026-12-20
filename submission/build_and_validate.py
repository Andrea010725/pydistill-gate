#!/usr/bin/env python3
"""Strict OpenAI Skills-only Agent Plugin validator and clean ZIP packager.

Validates:
- plugin.json schema, field length limits (displayName <= 30, shortDescription <= 30,
  longDescription <= 4000, defaultPrompt <= 3 items & <= 128 chars each)
- WCAG contrast ratios for brandColor (vs #FFFFFF >= 2:1) and brandColorDark (vs #212121 >= 2:1)
- Visual asset rules (relative ./ paths, <= 5 MiB, square >= 48px and <= 4096px for icons/logos)
- HTTPS compliance URLs (websiteURL, supportURL, privacyPolicyURL, termsOfServiceURL)
- SKILL.md frontmatter and absence of stale/networked install assumptions
- Static security audit of bundled Python scripts (no network imports, no shell=True/os.system/eval/exec)
- Clean deterministic ZIP build under dist/pydistill-gate-<version>.zip + isolated smoke test
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import List, Tuple

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DIST_DIR = ROOT / "dist"

ALLOWED_CATEGORIES = {
    "Productivity",
    "Developer Tools",
    "Business & Operations",
    "Data & Analytics",
    "Creativity",
    "Education",
    "Finance",
    "Lifestyle",
    "Shopping",
}
FORBIDDEN_NAME_TOKENS = ("mcp", "plugin")
FORBIDDEN_NET_MODULES = {
    "urllib",
    "urllib3",
    "http",
    "requests",
    "httpx",
    "aiohttp",
    "socket",
    "ssl",
    "ftplib",
    "smtplib",
    "xmlrpc",
    "webbrowser",
}
MAX_IMAGE_BYTES = 5 * 1024 * 1024


def _hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    if not re.fullmatch(r"#[0-9a-fA-F]{6}", hex_color):
        raise ValueError(f"Invalid 6-digit hex color: {hex_color!r}")
    return int(hex_color[1:3], 16), int(hex_color[3:5], 16), int(hex_color[5:7], 16)


def _relative_luminance(rgb: Tuple[int, int, int]) -> float:
    def _chan(c: int) -> float:
        s = c / 255.0
        return s / 12.92 if s <= 0.03928 else ((s + 0.055) / 1.055) ** 2.4

    r, g, b = rgb
    return 0.2126 * _chan(r) + 0.7152 * _chan(g) + 0.0722 * _chan(b)


def _contrast_ratio(hex1: str, hex2: str) -> float:
    l1 = _relative_luminance(_hex_to_rgb(hex1))
    l2 = _relative_luminance(_hex_to_rgb(hex2))
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def _resolve_relative_asset(rel_str: str, label: str, errors: List[str]) -> Path | None:
    if not isinstance(rel_str, str) or not rel_str.startswith("./"):
        errors.append(f"{label} must be a relative path starting with './': got {rel_str!r}")
        return None
    resolved = (ROOT / rel_str).resolve()
    try:
        resolved.relative_to(ROOT.resolve())
    except ValueError:
        errors.append(f"{label} escapes plugin root: {rel_str!r}")
        return None
    if not resolved.exists() or not resolved.is_file():
        errors.append(f"{label} does not exist: {rel_str}")
        return None
    return resolved


def validate_manifest(errors: List[str]) -> dict:
    manifest_path = ROOT / "plugin.json"
    if not manifest_path.exists():
        errors.append("Missing root plugin.json")
        return {}
    data = json.loads(manifest_path.read_text(encoding="utf-8"))

    if data.get("$schema") != "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json":
        errors.append(f"Unexpected $schema: {data.get('$schema')!r}")

    name = data.get("name", "")
    if not isinstance(name, str) or not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", name) or len(name) > 64:
        errors.append(f"Invalid plugin name (must be lowercase kebab-case <= 64 chars): {name!r}")

    version = data.get("version", "")
    if not isinstance(version, str) or not re.fullmatch(r"\d+\.\d+\.\d+", version):
        errors.append(f"Invalid semver version: {version!r}")

    if "mcpServers" in data:
        errors.append("Skills-only plugin must not declare mcpServers")

    skills_rel = data.get("skills", "")
    if not isinstance(skills_rel, str) or not skills_rel.startswith("./"):
        errors.append(f"skills path must start with './': {skills_rel!r}")

    ext_openai = data.get("extensions", {}).get("com.openai", {})
    if ext_openai.get("requires_local_executor"):
        errors.append("requires_local_executor should not be enabled for portable sandbox skills-only plugin")
    if "hooks" in ext_openai:
        errors.append("Public Skills-only bundle should not ship local PATH-dependent hooks")

    iface = ext_openai.get("interface", {})
    display_name = iface.get("displayName", "")
    if not isinstance(display_name, str) or not display_name or "\n" in display_name or len(display_name) > 30:
        errors.append(f"interface.displayName must be 1 line and <= 30 chars (got {len(str(display_name))})")
    lower_dn_tokens = re.findall(r"[a-z0-9]+", display_name.lower())
    for bad in FORBIDDEN_NAME_TOKENS:
        if bad in lower_dn_tokens:
            errors.append(f"interface.displayName must not contain redundant term {bad!r}: {display_name!r}")

    short_desc = iface.get("shortDescription", "")
    if not isinstance(short_desc, str) or not short_desc or "\n" in short_desc or len(short_desc) > 30:
        errors.append(
            f"interface.shortDescription must be 1 line and <= 30 chars for final submission (got {len(str(short_desc))}: {short_desc!r})"
        )

    long_desc = iface.get("longDescription", "")
    if not isinstance(long_desc, str) or not long_desc or len(long_desc) > 4000:
        errors.append(f"interface.longDescription must be 1..4000 chars (got {len(str(long_desc))})")

    dev_name = iface.get("developerName", "")
    if not isinstance(dev_name, str) or not dev_name or len(dev_name) > 120:
        errors.append("interface.developerName must be 1..120 chars")

    cat = iface.get("category", "")
    if cat not in ALLOWED_CATEGORIES:
        errors.append(f"interface.category {cat!r} not in allowed set {sorted(ALLOWED_CATEGORIES)}")

    caps = iface.get("capabilities", [])
    if not isinstance(caps, list) or not caps or any(not isinstance(c, str) or len(c) > 120 for c in caps):
        errors.append("interface.capabilities must be a non-empty list of strings (<= 120 chars each)")

    prompts = iface.get("defaultPrompt", [])
    if not isinstance(prompts, list) or not (1 <= len(prompts) <= 3):
        errors.append("interface.defaultPrompt must be a list of 1..3 prompts")
    else:
        if len(set(prompts)) != len(prompts):
            errors.append("interface.defaultPrompt items must be unique")
        for idx, pr in enumerate(prompts):
            if not isinstance(pr, str) or not pr or "\n" in pr or len(pr) > 128:
                errors.append(f"interface.defaultPrompt[{idx}] must be single-line and <= 128 chars (got {len(str(pr))})")

    for url_key in ("websiteURL", "supportURL", "privacyPolicyURL", "termsOfServiceURL"):
        u = iface.get(url_key, "")
        if not isinstance(u, str) or not u.startswith("https://") or len(u) > 1024 or "@" in u.split("/")[2]:
            errors.append(f"interface.{url_key} must be a valid HTTPS URL <= 1024 chars without credentials: {u!r}")

    bc_light = iface.get("brandColor", "")
    try:
        cr_light = _contrast_ratio(bc_light, "#FFFFFF")
        if cr_light < 2.0:
            errors.append(f"interface.brandColor {bc_light} contrast vs #FFFFFF is {cr_light:.2f}:1 (< 2.0:1)")
    except ValueError as exc:
        errors.append(str(exc))

    bc_dark = iface.get("brandColorDark", "")
    try:
        cr_dark = _contrast_ratio(bc_dark, "#212121")
        if cr_dark < 2.0:
            errors.append(f"interface.brandColorDark {bc_dark} contrast vs #212121 is {cr_dark:.2f}:1 (< 2.0:1)")
    except ValueError as exc:
        errors.append(str(exc))

    for img_key in ("composerIcon", "logo", "logoDark"):
        p = _resolve_relative_asset(iface.get(img_key, ""), f"interface.{img_key}", errors)
        if p is not None:
            if p.stat().st_size > MAX_IMAGE_BYTES:
                errors.append(f"{img_key} exceeds 5 MiB limit")
            with Image.open(p) as im:
                w, h = im.size
                if w != h:
                    errors.append(f"{img_key} must be square, got {w}x{h}")
                if not (48 <= w <= 4096):
                    errors.append(f"{img_key} dimensions {w}x{h} outside [48, 4096]")

    screenshots = iface.get("screenshots", [])
    if not isinstance(screenshots, list) or not screenshots:
        errors.append("interface.screenshots should include at least one screenshot")
    else:
        for idx, s_rel in enumerate(screenshots):
            p = _resolve_relative_asset(s_rel, f"interface.screenshots[{idx}]", errors)
            if p is not None:
                if p.stat().st_size > MAX_IMAGE_BYTES:
                    errors.append(f"screenshots[{idx}] exceeds 5 MiB limit")
                with Image.open(p) as im:
                    w, h = im.size
                    if w < 48 or h < 48 or w > 4096 or h > 4096:
                        errors.append(f"screenshots[{idx}] dimensions {w}x{h} outside [48, 4096]")

    return data


def validate_skills_and_security(errors: List[str]) -> None:
    skill_dir = ROOT / "skills" / "pydistill-gate"
    skill_md = skill_dir / "SKILL.md"
    if not skill_md.exists():
        errors.append("Missing skills/pydistill-gate/SKILL.md")
        return

    text = skill_md.read_text(encoding="utf-8")
    m = re.match(r"^---\n(.*?)\n---\n", text, flags=re.DOTALL)
    if not m:
        errors.append("SKILL.md missing YAML frontmatter")
    else:
        fm = m.group(1)
        if "name: pydistill-gate" not in fm:
            errors.append("SKILL.md frontmatter must declare 'name: pydistill-gate'")
        if "description:" not in fm:
            errors.append("SKILL.md frontmatter missing 'description:'")

    for stale in ("tokendiet", "uvx", "hook-gate", "run-cmd"):
        if stale in text.lower():
            errors.append(f"SKILL.md contains stale/disallowed reference: {stale!r}")

    scripts_dir = skill_dir / "scripts"
    py_files = sorted(scripts_dir.glob("*.py"))
    if not py_files:
        errors.append("No Python scripts found in skills/pydistill-gate/scripts/")
        return

    for py_path in py_files:
        src = py_path.read_text(encoding="utf-8")
        try:
            tree = ast.parse(src, filename=str(py_path))
        except SyntaxError as exc:
            errors.append(f"SyntaxError in {py_path.name}: {exc}")
            continue

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in FORBIDDEN_NET_MODULES:
                        errors.append(f"Forbidden network import {alias.name!r} in {py_path.name}")
                    if py_path.name == "distill.py" and top == "subprocess":
                        errors.append("distill.py must remain pure read-only with zero subprocess imports")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                if top in FORBIDDEN_NET_MODULES:
                    errors.append(f"Forbidden network import from {node.module!r} in {py_path.name}")
                if py_path.name == "distill.py" and top == "subprocess":
                    errors.append("distill.py must remain pure read-only with zero subprocess imports")
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in ("eval", "exec"):
                    errors.append(f"Forbidden call {node.func.id}() in {py_path.name}")
                if isinstance(node.func, ast.Attribute) and node.func.attr == "system":
                    errors.append(f"Forbidden os.system() call in {py_path.name}")
                for kw in node.keywords:
                    if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                        errors.append(f"Forbidden shell=True in {py_path.name}")


def build_zip(manifest: dict) -> Path:
    DIST_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = DIST_DIR / f"{manifest['name']}-{manifest['version']}.zip"
    include_paths: List[Path] = [ROOT / "plugin.json", ROOT / "LICENSE"]
    for folder in ("assets", "skills"):
        base = ROOT / folder
        for p in sorted(base.rglob("*")):
            if not p.is_file():
                continue
            if any(part in ("__pycache__", ".git") or part == ".DS_Store" for part in p.parts):
                continue
            if p.suffix in (".pyc", ".pyo"):
                continue
            include_paths.append(p)

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for p in include_paths:
            arcname = p.relative_to(ROOT).as_posix()
            zf.write(p, arcname=arcname)
    return zip_path


def smoke_test_zip(zip_path: Path, errors: List[str]) -> None:
    """Unzip into an isolated temp dir and verify bundled scripts work standalone."""
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(td)
        skill_root = td / "skills" / "pydistill-gate"
        script = skill_root / "scripts" / "pydistill_gate.py"
        sample_log = skill_root / "assets" / "sample_train.log"

        p1 = subprocess.run(
            [sys.executable, str(script), "inspect", str(sample_log)],
            cwd=str(td),
            capture_output=True,
            text=True,
            timeout=15,
        )
        if p1.returncode != 0 or "val_loss=NaN" not in p1.stdout:
            errors.append(f"ZIP smoke test `inspect` failed: rc={p1.returncode}, stderr={p1.stderr}")

        try:
            import numpy  # noqa: F401

            has_np = True
        except ImportError:
            has_np = False

        if has_np:
            focal_gate = skill_root / "assets" / "focal_loss.gate.py"
            p2 = subprocess.run(
                [sys.executable, str(script), "gate", str(focal_gate)],
                cwd=str(td),
                capture_output=True,
                text=True,
                timeout=20,
            )
            if p2.returncode != 0 or "Decision: ACCEPT" not in p2.stdout:
                errors.append(f"ZIP smoke test `gate` failed: rc={p2.returncode}, stdout={p2.stdout}, stderr={p2.stderr}")


def main() -> int:
    errors: List[str] = []
    manifest = validate_manifest(errors)
    validate_skills_and_security(errors)

    if errors:
        print("VALIDATION FAILED:")
        for err in errors:
            print(f"  - {err}")
        return 1

    zip_path = build_zip(manifest)
    smoke_test_zip(zip_path, errors)
    if errors:
        print("ZIP SMOKE TEST FAILED:")
        for err in errors:
            print(f"  - {err}")
        return 1

    with zipfile.ZipFile(zip_path, "r") as zf:
        entries = zf.namelist()
    print(f"VALIDATION PASSED: 0 errors, 0 warnings")
    print(f"Built clean OpenAI Skills-only ZIP: {zip_path} ({zip_path.stat().st_size:,} bytes, {len(entries)} files)")
    for entry in entries:
        print(f"  - {entry}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
