#!/usr/bin/env python3
"""Generate OpenAI-compliant square icons, logos, and showcase screenshots for PyDistill Gate."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT / "assets"


def _load_font(size: int, mono: bool = False, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/System/Library/Fonts/Menlo.ttc",
            "/System/Library/Fonts/SFNSMono.ttf",
            "/Library/Fonts/Courier New.ttf",
        ]
        if mono
        else (
            [
                "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
                "/System/Library/Fonts/Helvetica.ttc",
                "/System/Library/Fonts/SFNS.ttf",
            ]
            if bold
            else [
                "/System/Library/Fonts/Helvetica.ttc",
                "/System/Library/Fonts/SFNS.ttf",
                "/System/Library/Fonts/Supplemental/Arial.ttf",
            ]
        )
    )
    for path in candidates:
        p = Path(path)
        if p.exists():
            try:
                idx = 1 if (bold and path.endswith(".ttc")) else 0
                return ImageFont.truetype(str(p), size=size, index=idx)
            except Exception:
                try:
                    return ImageFont.truetype(str(p), size=size)
                except Exception:
                    continue
    return ImageFont.load_default()


def draw_mark(size: int, bg_hex: str, fg_hex: str, accent_hex: str, border_hex: str | None = None) -> Image.Image:
    """Render a crisp 4x-supersampled square geometric icon (distill funnel + 3-layer gate)."""
    scale = 4
    s = size * scale
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    pad = int(s * 0.06)
    radius = int(s * 0.22)
    draw.rounded_rectangle(
        [pad, pad, s - pad, s - pad],
        radius=radius,
        fill=bg_hex,
        outline=border_hex,
        width=int(s * 0.018) if border_hex else 0,
    )

    # Top funnel / distillation prism
    funnel_pts = [
        (int(s * 0.22), int(s * 0.22)),
        (int(s * 0.78), int(s * 0.22)),
        (int(s * 0.57), int(s * 0.47)),
        (int(s * 0.43), int(s * 0.47)),
    ]
    draw.polygon(funnel_pts, fill=fg_hex)

    # Narrow distilled stream
    draw.rounded_rectangle(
        [int(s * 0.46), int(s * 0.45), int(s * 0.54), int(s * 0.56)],
        radius=int(s * 0.02),
        fill=accent_hex,
    )

    # Three-layer horizontal verification gate bars + checkmark accents
    bar_y = [0.59, 0.68, 0.77]
    bar_widths = [0.56, 0.46, 0.36]
    bar_h = int(s * 0.055)
    for idx, (yf, wf) in enumerate(zip(bar_y, bar_widths)):
        x0 = int(s * (0.5 - wf / 2.0))
        x1 = int(s * (0.5 + wf / 2.0))
        y0 = int(s * yf)
        color = accent_hex if idx == 2 else fg_hex
        draw.rounded_rectangle([x0, y0, x1, y0 + bar_h], radius=bar_h // 2, fill=color)

    return img.resize((size, size), Image.Resampling.LANCZOS)


def _draw_window_chrome(draw: ImageDraw.ImageDraw, w: int, h: int, title: str, badge: str) -> int:
    # Background gradient-like layered surface
    draw.rectangle([0, 0, w, h], fill="#0B1220")
    # Main card
    card = [48, 44, w - 48, h - 44]
    draw.rounded_rectangle(card, radius=20, fill="#111827", outline="#1F2937", width=2)

    # Title bar
    draw.rounded_rectangle([48, 44, w - 48, 108], radius=20, fill="#0F172A")
    draw.rectangle([48, 88, w - 48, 108], fill="#0F172A")
    draw.line([48, 108, w - 48, 108], fill="#1E293B", width=2)

    # Window dots
    for i, col in enumerate(("#EF4444", "#F59E0B", "#10B981")):
        cx = 84 + i * 26
        draw.ellipse([cx - 7, 70, cx + 7, 84], fill=col)

    f_title = _load_font(20, mono=False, bold=True)
    f_badge = _load_font(16, mono=True, bold=True)
    draw.text((178, 65), title, font=f_title, fill="#E2E8F0")

    # Right pill badge
    bbox = draw.textbbox((0, 0), badge, font=f_badge)
    bw = bbox[2] - bbox[0] + 28
    bx0 = w - 76 - bw
    draw.rounded_rectangle([bx0, 61, w - 76, 93], radius=14, fill="#0F766E")
    draw.text((bx0 + 14, 67), badge, font=f_badge, fill="#CCFBF1")
    return 134


def make_screenshot_distill(out_path: Path) -> None:
    w, h = 1280, 800
    img = Image.new("RGB", (w, h), "#0B1220")
    draw = ImageDraw.Draw(img)
    y = _draw_window_chrome(draw, w, h, "PyDistill Gate — Deterministic Training Log Distillation", "ZERO-DEPENDENCY")

    f_h = _load_font(26, mono=False, bold=True)
    f_sub = _load_font(18, mono=False, bold=False)
    f_mono = _load_font(18, mono=True, bold=False)
    f_mono_b = _load_font(18, mono=True, bold=True)

    draw.text((84, y), "Collapse 412 repetitive step lines -> 714 est. tokens (-91.7%)", font=f_h, fill="#F8FAFC")
    y += 38
    draw.text((84, y), "Unsupervised template clustering preserves boundaries, restarts, and NaN/Inf anomalies.", font=f_sub, fill="#94A3B8")
    y += 42

    # Terminal box
    draw.rounded_rectangle([84, y, w - 84, h - 84], radius=14, fill="#090D16", outline="#1E293B", width=2)
    ty = y + 26
    tx = 110
    lines: list[Tuple[str, str, bool]] = [
        ("$ python3 scripts/pydistill_gate.py inspect assets/sample_train.log", "#2DD4BF", True),
        ("", "#94A3B8", False),
        ("[inspect: 8,592 -> 714 est. tokens (-91.7%)]", "#34D399", True),
        ("LOG sample_train.log: 412 lines -> 10 distinct templates (unsupervised clustering)", "#E2E8F0", False),
        ("  header_comments:", "#94A3B8", False),
        ("    # Experiment: resnet_focal_ablation_v2", "#CBD5E1", False),
        ("    # Note: run restarted after lr_spike at epoch 12; ignore NaN checkpoints", "#CBD5E1", False),
        ("  dominant_patterns (collapsed):", "#94A3B8", False),
        ("    [x370 | L4..L411]  2026-12-01T10:01:01Z [STEP] run=1 epoch=1 step=01 train_loss=1.974", "#64748B", False),
        ("    [x36  | L14..L412] 2026-12-01T10:01:59Z [EVAL] run=1 epoch=1 val_loss=1.158", "#64748B", False),
        ("  anomaly_lines (2 matches, preserved verbatim):", "#FBBF24", True),
        ("    L135: [EVAL] run=1 epoch=12 val_loss=NaN grad_norm=142.800 ckpt=ckpt_r1_e12.pt", "#F87171", True),
        ("    L136: [WARNING] Divergence detected (val_loss=NaN); restarting with lr=1e-4", "#F87171", True),
        ("  tail:", "#94A3B8", False),
        ("    L412: [EVAL] run=2 epoch=24 train_loss=0.056 val_loss=0.071 grad_norm=0.410", "#34D399", False),
    ]
    for text, color, is_bold in lines:
        if text:
            draw.text((tx, ty), text, font=f_mono_b if is_bold else f_mono, fill=color)
        ty += 30

    img.save(out_path, format="PNG", optimize=True)


def make_screenshot_gate(out_path: Path) -> None:
    w, h = 1280, 800
    img = Image.new("RGB", (w, h), "#0B1220")
    draw = ImageDraw.Draw(img)
    y = _draw_window_chrome(draw, w, h, "PyDistill Gate — Three-Layer Numerical Verification Gate", "ACCEPT / FAIL / INSUFFICIENT")

    f_h = _load_font(26, mono=False, bold=True)
    f_sub = _load_font(18, mono=False, bold=False)
    f_mono = _load_font(17, mono=True, bold=False)
    f_mono_b = _load_font(17, mono=True, bold=True)
    f_card = _load_font(18, mono=False, bold=True)

    draw.text((84, y), "Catch false-passing math tests with orthogonal Evidence Receipts", font=f_h, fill="#F8FAFC")
    y += 38
    draw.text((84, y), "Every gate enforces @contract + @self_consistency + @definition_anchor.", font=f_sub, fill="#94A3B8")
    y += 42

    # Top terminal: ACCEPT
    draw.rounded_rectangle([84, y, w - 84, y + 250], radius=14, fill="#090D16", outline="#0F766E", width=2)
    ty = y + 20
    accept_lines: list[Tuple[str, str, bool]] = [
        ("$ python3 scripts/pydistill_gate.py gate assets/focal_loss.gate.py", "#2DD4BF", True),
        ("=== EVIDENCE RECEIPT (focal_loss.gate.py) ===", "#E2E8F0", True),
        ("  [1] Contract          PASS (1)   (finite on extreme & saturated logits, gamma=0..2)", "#34D399", False),
        ("  [2] Self-Consistent   PASS (1)   (check_gradcheck max_err=1.65e-10)", "#34D399", False),
        ("  [3] Def-Anchor        PASS (1)   (gamma0_ce_err=2.78e-17, uniform_err=0.00e+00)", "#34D399", False),
        ("Decision: ACCEPT   (exit 0 — all three orthogonal evidence layers passed)", "#34D399", True),
    ]
    for text, color, is_bold in accept_lines:
        draw.text((110, ty), text, font=f_mono_b if is_bold else f_mono, fill=color)
        ty += 34

    # Bottom two cards: FAIL (vacuous bug caught) vs INSUFFICIENT_EVIDENCE
    by = y + 278
    mid = w // 2
    # Left card: FAIL
    draw.rounded_rectangle([84, by, mid - 14, h - 76], radius=14, fill="#160F14", outline="#991B1B", width=2)
    draw.text((108, by + 18), "Buggy impl: returns loss=0, grad=0", font=f_card, fill="#FCA5A5")
    fail_lines = [
        ("[1] Contract         PASS (1)", "#34D399"),
        ("[2] Self-Consistent  PASS (1)  <- gradcheck fooled!", "#FBBF24"),
        ("[3] Def-Anchor       FAIL (1/1)", "#F87171"),
        ("Decision: FAIL (exit 1) + +-6 line crash pin", "#F87171"),
    ]
    fy = by + 58
    for text, color in fail_lines:
        draw.text((108, fy), text, font=f_mono, fill=color)
        fy += 32

    # Right card: INSUFFICIENT_EVIDENCE
    draw.rounded_rectangle([mid + 14, by, w - 84, h - 76], radius=14, fill="#16140D", outline="#92400E", width=2)
    draw.text((mid + 38, by + 18), "Plain untagged test script (exits 0)", font=f_card, fill="#FDE68A")
    ins_lines = [
        ("[1] Contract         MISSING", "#FBBF24"),
        ("[2] Self-Consistent  MISSING", "#FBBF24"),
        ("[3] Def-Anchor       MISSING", "#FBBF24"),
        ("Decision: INSUFFICIENT_EVIDENCE (exit 2)", "#FBBF24"),
    ]
    iy = by + 58
    for text, color in ins_lines:
        draw.text((mid + 38, iy), text, font=f_mono, fill=color)
        iy += 32

    img.save(out_path, format="PNG", optimize=True)


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    # Square icons & logos (>= 48x48, <= 4096x4096, <= 5 MiB)
    draw_mark(256, bg_hex="#0F766E", fg_hex="#F8FAFC", accent_hex="#5EEAD4").save(
        ASSETS_DIR / "icon.png", format="PNG", optimize=True
    )
    draw_mark(512, bg_hex="#0F766E", fg_hex="#FFFFFF", accent_hex="#5EEAD4").save(
        ASSETS_DIR / "logo.png", format="PNG", optimize=True
    )
    draw_mark(512, bg_hex="#0D1F22", fg_hex="#E2E8F0", accent_hex="#2DD4BF", border_hex="#2DD4BF").save(
        ASSETS_DIR / "logo-dark.png", format="PNG", optimize=True
    )
    make_screenshot_distill(ASSETS_DIR / "screenshot-1-distill.png")
    make_screenshot_gate(ASSETS_DIR / "screenshot-2-gate.png")
    print(f"Generated 5 visual assets in {ASSETS_DIR}")


if __name__ == "__main__":
    main()
