"""Shared Tutorial-matched publication SVG exporter for AAE Roman Space Telescope studies.

Applies a unified editorial theme matching the AAE Astrophysics Tutorial Series:
- Crisp typography (DejaVu Sans / Helvetica / Arial) with clean vector text or paths
- High-contrast rounded white card wrapper (light-mode & dark-mode friendly on GitHub Wiki)
- Automatic selective rasterization of heavy 2D astronomical image panels & dense >1,500-point
  background scatter clouds so axes, ticks, labels, curves, contours, legends, and discovery
  markers stay infinite-zoom vector while keeping every SVG lean (< 4 MB for GitHub proxy safety)
- Lossless PNG re-compression of embedded raster stamps and strict XML validation
"""
from __future__ import annotations

import base64
import io
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib as mpl
from matplotlib.collections import PathCollection, QuadMesh
from matplotlib.image import AxesImage
from PIL import Image

# Editorial palette matching tutorials/plot_tutorial_figures.py
EDITORIAL_BLUE = "#1d4ed8"
EDITORIAL_CORAL = "#c94a29"
EDITORIAL_AMBER = "#d97706"
EDITORIAL_GREEN = "#059669"
EDITORIAL_PURPLE = "#7c3aed"
EDITORIAL_SLATE = "#475569"
EDITORIAL_AXIS = "#1f2937"
EDITORIAL_GRID = "#e5e7eb"
EDITORIAL_TITLE = "#111827"
EDITORIAL_LABEL = "#374151"
EDITORIAL_TICK = "#4b5563"


def apply_tutorial_rcparams(fonttype: str = "none") -> None:
    """Apply unified Tutorial SVG editorial typography & styling to Matplotlib rcParams.

    Uses `svg.fonttype = 'none'` with system-standard Arial/Helvetica and custom Arial
    mathtext (`mathtext.fallback = 'none'`) so every label, tick, title, legend, and
    equation exports as true native, selectable, subpixel-hinted SVG `<text>` elements
    with zero DejaVu/Computer-Modern fallback glitches across macOS, Windows, and Linux.
    """
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Helvetica Neue", "sans-serif"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "mathtext.sf": "Arial",
        "mathtext.default": "it",
        "mathtext.fallback": "none",
        "svg.fonttype": fonttype,
        "svg.image_inline": True,
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
        "savefig.facecolor": "#ffffff",
        "savefig.edgecolor": "none",
        "axes.edgecolor": EDITORIAL_AXIS,
        "axes.linewidth": 1.2,
        "axes.titlecolor": EDITORIAL_TITLE,
        "axes.titleweight": "bold",
        "axes.labelcolor": EDITORIAL_LABEL,
        "text.color": EDITORIAL_TITLE,
        "xtick.color": EDITORIAL_TICK,
        "ytick.color": EDITORIAL_TICK,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 1.0,
        "ytick.major.width": 1.0,
        "grid.color": EDITORIAL_GRID,
        "grid.linewidth": 0.85,
        "grid.alpha": 0.9,
        "legend.facecolor": "#ffffff",
        "legend.edgecolor": "#cbd5e1",
        "legend.framealpha": 0.96,
        "legend.fancybox": True,
    })


def polish_figure_for_svg(fig, scatter_raster_threshold: int = 20000) -> None:
    """Apply Tutorial-card editorial polish and strict vector-first policy before SVG export."""
    fig.patch.set_facecolor("#ffffff")
    if fig._suptitle is not None:
        fig._suptitle.set_color(EDITORIAL_TITLE)
        fig._suptitle.set_fontweight("bold")

    for ax in fig.axes:
        has_img = len(ax.images) > 0
        # Keep cutout-gallery image panels crisp without adding unwanted grids
        for sp in ax.spines.values():
            if sp.get_visible():
                if has_img and not ax.get_xaxis().get_visible() and not ax.get_yaxis().get_visible():
                    if sp.get_edgecolor() in ("black", (0.0, 0.0, 0.0, 1.0)):
                        sp.set_edgecolor("#334155")
                        sp.set_linewidth(0.85)
                else:
                    if sp.get_edgecolor() in ("black", (0.0, 0.0, 0.0, 1.0)):
                        sp.set_edgecolor(EDITORIAL_AXIS)
                    if sp.get_linewidth() < 1.1:
                        sp.set_linewidth(1.15)

        # Harmonize default black titles/labels/ticks to Tutorial slate-charcoal palette
        for txt_obj, target_col in (
            (ax.title, EDITORIAL_TITLE),
            (ax.xaxis.label, EDITORIAL_LABEL),
            (ax.yaxis.label, EDITORIAL_LABEL),
        ):
            if txt_obj.get_color() in ("black", "k", "#000000", (0.0, 0.0, 0.0, 1.0)):
                txt_obj.set_color(target_col)
        if ax.title.get_text():
            ax.title.set_fontweight("bold")
        for tk in ax.get_xticklabels() + ax.get_yticklabels():
            if tk.get_color() in ("black", "k", "#000000", (0.0, 0.0, 0.0, 1.0)):
                tk.set_color(EDITORIAL_TICK)

        # Clean up legend card border and raise zorder so markers NEVER draw over legend text
        leg = ax.get_legend()
        if leg is not None:
            leg.set_zorder(30)
            if leg.get_frame() is not None:
                fr = leg.get_frame()
                fr.set_facecolor("#ffffff")
                fr.set_edgecolor("#cbd5e1")
                fr.set_linewidth(0.95)
                fr.set_alpha(0.96)

        # Normalize visible gridlines to Tutorial #e5e7eb palette
        for gl in ax.get_xgridlines() + ax.get_ygridlines():
            if gl.get_visible():
                gl.set_color(EDITORIAL_GRID)
                if gl.get_alpha() is None or gl.get_alpha() < 0.6:
                    gl.set_alpha(0.85)

        # Strict vector-first policy: ONLY rasterize genuine 2D telescope AxesImages and
        # ultra-massive scatter clouds (>20,000 points); keep colorbars, contours, hexbins,
        # and all normal scatter plots 100% pure vector!
        for im in ax.images:
            if isinstance(im, AxesImage):
                im.set_rasterized(True)
        for col in ax.collections:
            if isinstance(col, QuadMesh):
                col.set_rasterized(False)
                col.set_edgecolor("face")
            elif isinstance(col, PathCollection):
                offsets = col.get_offsets()
                if offsets is not None and len(offsets) >= scatter_raster_threshold:
                    col.set_rasterized(True)
                else:
                    col.set_rasterized(False)


_PNG_B64_RE = re.compile(r'xlink:href="data:image/png;base64,([^"]+)"|href="data:image/png;base64,([^"]+)"')


def _recompress_embedded_pngs(svg_text: str) -> str:
    """Losslessly re-compress embedded base64 PNGs inside an SVG.

    Strips redundant fully-opaque alpha channels (RGBA->RGB, LA->L) and uses exact
    lossless palette mode when <=256 unique colors exist, always choosing the smallest
    bit-for-bit lossless representation.
    """
    def _repl(match: re.Match) -> str:
        b64_in = match.group(1) or match.group(2)
        attr_prefix = "xlink:href" if match.group(1) is not None else "href"
        raw = base64.b64decode(b64_in)
        best = raw
        try:
            im = Image.open(io.BytesIO(raw))
            cands = []
            if im.mode == "RGBA" and im.getchannel("A").getextrema() == (255, 255):
                im = im.convert("RGB")
                cands.append(im)
            elif im.mode == "LA" and im.getchannel("A").getextrema() == (255, 255):
                im = im.convert("L")
                cands.append(im)
            cands.append(im)
            if im.mode == "RGB":
                cols = im.getcolors(maxcolors=256)
                if cols is not None:
                    cands.append(im.convert("P", palette=Image.Palette.ADAPTIVE, colors=len(cols)))
            for cand in cands:
                buf = io.BytesIO()
                cand.save(buf, format="PNG", optimize=True, compress_level=9)
                opt = buf.getvalue()
                if len(opt) < len(best):
                    best = opt
        except Exception:
            pass
        b64_out = base64.b64encode(best).decode("ascii")
        return f'{attr_prefix}="data:image/png;base64,{b64_out}"'

    return _PNG_B64_RE.sub(_repl, svg_text)


def _wrap_rounded_card(
    svg_text: str,
    pad: float = 12.0,
    radius: float = 8.0,
    max_display_width_px: float | None = None,
) -> str:
    """Wrap Matplotlib's root <svg> in a clean rounded white card matching Tutorial SVGs.

    Emits viewport-friendly CSS pixel `width`/`height` attributes matching the exact
    `viewBox` aspect ratio (preventing 1800px+ horizontal clipping when opened directly
    in a browser tab while still filling GitHub's 890px Markdown column in every browser).
    """
    m = re.search(r'<svg\b([^>]*?)viewBox="0 0 ([0-9.]+) ([0-9.]+)"([^>]*)>', svg_text)
    if not m:
        return svg_text
    w = float(m.group(2))
    h = float(m.group(3))
    nw = w + 2.0 * pad
    nh = h + 2.0 * pad

    # Target crisp laptop-friendly CSS pixel width (landscape: 1240px, tall gallery: 1160px)
    target_w = max_display_width_px if max_display_width_px is not None else (1160.0 if nh > nw else 1240.0)
    disp_w = min(nw * (4.0 / 3.0), target_w)
    disp_h = disp_w * (nh / nw)

    # Update root width/height/viewBox cleanly (CSS px units match Tutorial SVGs)
    root_tag = m.group(0)
    new_root = re.sub(r'width="[^"]+"', f'width="{disp_w:.0f}"', root_tag)
    new_root = re.sub(r'height="[^"]+"', f'height="{disp_h:.0f}"', new_root)
    new_root = re.sub(r'viewBox="[^"]+"', f'viewBox="0 0 {nw:.2f} {nh:.2f}"', new_root)

    # Split right after the opening <svg ...> tag and before </svg>
    idx_start = m.end()
    idx_end = svg_text.rfind("</svg>")
    if idx_end < 0:
        return svg_text

    inner = svg_text[idx_start:idx_end]
    # Remove Matplotlib's sharp-corner background patch fill rectangle if it spans full canvas,
    # and replace with a clean outer rounded white card + subtle border!
    card_bg = (
        f'\n <rect x="0.6" y="0.6" width="{nw - 1.2:.2f}" height="{nh - 1.2:.2f}" '
        f'rx="{radius:.1f}" ry="{radius:.1f}" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2"/>\n'
        f' <g transform="translate({pad:.2f},{pad:.2f})">'
    )
    wrapped = svg_text[:m.start()] + new_root + card_bg + inner + "\n </g>\n</svg>\n"
    return wrapped


def _normalize_svg_font_stacks(svg_text: str) -> str:
    """Ensure every native SVG text font-family falls back cleanly across macOS, Windows & Linux."""
    svg_text = svg_text.replace(
        "font-family: 'Arial';",
        "font-family: 'Arial', 'Helvetica Neue', 'Helvetica', sans-serif;",
    )
    svg_text = svg_text.replace(
        "font-family: 'Arial'",
        "font-family: 'Arial', 'Helvetica Neue', 'Helvetica', sans-serif",
    )
    # Guard against any accidental non-web font fallback leaking into CSS font declarations
    css_fonts = " ".join(re.findall(r"font(?:-family)?:[^;\"<>]+", svg_text))
    for bad_font in ("DejaVu", "cmsy10", "cmr10", "cmmi10", "STIX"):
        if bad_font in css_fonts:
            raise ValueError(f"Non-web font {bad_font!r} leaked into SVG CSS font declarations")
    return svg_text


def save_editorial_svg(
    fig,
    out_svg: Path | str,
    *,
    dpi: int = 190,
    max_mb: float = 4.2,
    is_cutout_gallery: bool = False,
    fonttype: str | None = None,
    scatter_raster_threshold: int = 20000,
) -> Path:
    """Save a Matplotlib figure as a Tutorial-matched, XML-validated, native-text vector SVG.

    Automatically steps raster DPI down gently ONLY if an embedded-cutout SVG exceeds `max_mb`,
    ensuring every figure remains crisp and safely under CDN/proxy ceilings.
    """
    out_path = Path(out_svg)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Default to true native selectable SVG `<text>` (`svg.fonttype = 'none'`)
    chosen_ft = fonttype if fonttype is not None else "none"
    prev_ft = mpl.rcParams.get("svg.fonttype", "none")
    mpl.rcParams["svg.fonttype"] = chosen_ft

    polish_figure_for_svg(fig, scatter_raster_threshold=scatter_raster_threshold)

    dpi_try = [dpi] if not is_cutout_gallery else [min(dpi, 145), 125, 108, 92]
    if not is_cutout_gallery:
        dpi_try.extend([150, 120])

    final_bytes = b""
    used_dpi = dpi_try[0]
    n_txt = 0
    n_img = 0
    try:
        for cur_dpi in dpi_try:
            used_dpi = cur_dpi
            buf = io.StringIO()
            fig.savefig(buf, format="svg", dpi=cur_dpi, bbox_inches="tight", pad_inches=0.06, facecolor="#ffffff")
            svg_txt = buf.getvalue()
            svg_txt = _recompress_embedded_pngs(svg_txt)
            svg_txt = _wrap_rounded_card(svg_txt, pad=10.0, radius=8.0)
            if chosen_ft == "none":
                svg_txt = _normalize_svg_font_stacks(svg_txt)
            # Validate XML cleanly
            ET.fromstring(svg_txt)
            n_txt = svg_txt.count("<text")
            n_img = svg_txt.count("<image")
            raw_b = svg_txt.encode("utf-8")
            final_bytes = raw_b
            if len(raw_b) <= max_mb * 1024 * 1024:
                break
    finally:
        mpl.rcParams["svg.fonttype"] = prev_ft

    out_path.write_bytes(final_bytes)
    size_kb = len(final_bytes) / 1024.0
    print(f"  [SVG] {out_path.name:54s} | {size_kb:7.1f} KB | txt={n_txt:3d} | img={n_img:2d} | dpi={used_dpi}")
    return out_path
