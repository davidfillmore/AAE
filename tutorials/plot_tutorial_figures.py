#!/usr/bin/env python3
"""Generate original publication-grade vector SVG figures for the AAE Astrophysics Tutorial Series.

Zero third-party dependencies (Python 3 standard library only). Each figure is rendered as a
self-contained rounded white card so diagrams remain crisp and legible in both light and dark
Markdown/Wiki themes.

Usage:
    python3 tutorials/plot_tutorial_figures.py
"""
import math
from pathlib import Path
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Editorial color palette
BLUE = "#1d4ed8"
CYAN = "#0284c7"
CORAL = "#c94a29"
CRIMSON = "#dc2626"
AMBER = "#d97706"
GREEN = "#059669"
PURPLE = "#7c3aed"
SLATE = "#475569"
GRAY = "#6b7280"
LIGHT_GRAY = "#9ca3af"
AXIS = "#1f2937"
FONT = "DejaVu Sans, Helvetica, Arial, sans-serif"

# Fundamental SI physical constants (CODATA 2018 / IAU 2015 exact values)
H_PLANCK = 6.62607015e-34      # J s
C_LIGHT = 2.99792458e8         # m s^-1
K_BOLTZ = 1.380649e-23         # J K^-1
B_WIEN = 2.897771955e-3        # m K
SIGMA_SB = 5.670374419e-8      # W m^-2 K^-4


# ---------------------------------------------------------------------------
# SVG Primitives
# ---------------------------------------------------------------------------

def svg_wrap(width: int, height: int, title: str, body: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-label="{escape(title)}">\n'
        "  <style>\n"
        "    .bg { fill: #ffffff; }\n"
        "    .axis { stroke: #1f2937; stroke-width: 1.5; fill: none; }\n"
        "    .grid { stroke: #e5e7eb; stroke-width: 1; fill: none; }\n"
        f"    .title {{ font: 600 14.5px {FONT}; fill: #111827; }}\n"
        f"    .subtitle {{ font: 600 12.0px {FONT}; fill: #1f2937; }}\n"
        f"    .label {{ font: 11.2px {FONT}; fill: #374151; }}\n"
        f"    .tick {{ font: 10.2px {FONT}; fill: #4b5563; }}\n"
        f"    .note {{ font: 600 10.0px {FONT}; }}\n"
        f"    .small {{ font: 9.3px {FONT}; fill: #4b5563; }}\n"
        "  </style>\n"
        f'  <rect class="bg" width="{width}" height="{height}" rx="6"/>\n'
        f"{body}\n"
        "</svg>\n"
    )


def tsub(base: str, sub: str, trail: str = "") -> str:
    if trail:
        if trail.startswith(" "):
            return f'{base}<tspan dy="3" font-size="78%">{sub}</tspan><tspan dy="-3" dx="2">{trail.lstrip(" ")}</tspan>'
        return f'{base}<tspan dy="3" font-size="78%">{sub}</tspan><tspan dy="-3">{trail}</tspan>'
    return f'{base}<tspan dy="3" font-size="78%">{sub}</tspan>'


def tsup(base: str, sup: str, trail: str = "") -> str:
    if trail:
        return f'{base}<tspan dy="-3.5" font-size="78%">{sup}</tspan><tspan dy="3.5">{trail}</tspan>'
    return f'{base}<tspan dy="-3.5" font-size="78%">{sup}</tspan>'


def pill_text(x: float, y: float, text: str, color: str, w: float, h: float = 14.0,
              anchor: str = "middle", bold: bool = True, fill: str = "#ffffff", opacity: float = 0.92) -> str:
    if anchor == "middle":
        rx = x - w / 2.0
    elif anchor == "end":
        rx = x - w + 3.0
    else:
        rx = x - 3.0
    ry = y - h + 3.2
    fw = ";font-weight:600" if bold else ""
    rendered = text if "<tspan" in text else escape(text)
    return (
        f'  <rect x="{rx:.1f}" y="{ry:.1f}" width="{w:.1f}" height="{h:.1f}" rx="3" '
        f'fill="{fill}" fill-opacity="{opacity:.2f}"/>\n'
        f'  <text class="small" x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" '
        f'style="fill:{color}{fw}">{rendered}</text>'
    )


def polyline(pts, color: str, width: float = 2.2, dash: str = "", opacity: float = 1.0) -> str:
    if len(pts) < 2:
        return ""
    d = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    extra = f' stroke-dasharray="{dash}"' if dash else ""
    op = f' stroke-opacity="{opacity:.2f}"' if opacity < 0.999 else ""
    return (
        f'  <polyline points="{d}" fill="none" stroke="{color}" '
        f'stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round"{extra}{op}/>'
    )


def polygon(pts, fill: str, opacity: float = 1.0, stroke: str = "none", stroke_width: float = 1.0) -> str:
    d = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    return (
        f'  <polygon points="{d}" fill="{fill}" fill-opacity="{opacity:.2f}" '
        f'stroke="{stroke}" stroke-width="{stroke_width}"/>'
    )


def legend_box(x: float, y: float, w: float, items, row_h: float = 15.2):
    h = 9.0 + row_h * len(items)
    out = [
        f'  <rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
        f'rx="4" fill="#ffffff" fill-opacity="0.95" stroke="#cbd5e1" stroke-width="0.9"/>'
    ]
    for i, (color, dash, label) in enumerate(items):
        cy = y + 12.2 + i * row_h
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        out.append(
            f'  <line x1="{x+8:.1f}" y1="{cy:.1f}" x2="{x+24:.1f}" y2="{cy:.1f}" '
            f'stroke="{color}" stroke-width="2.2"{extra}/>'
        )
        rendered = label if "<tspan" in label else escape(label)
        out.append(
            f'  <text class="small" x="{x+30:.1f}" y="{cy+3.2:.1f}" style="fill:#1f2937">{rendered}</text>'
        )
    return out


def arrow_line(x1: float, y1: float, x2: float, y2: float, color: str, width: float = 2.0, head: float = 7.0) -> str:
    ang = math.atan2(y2 - y1, x2 - x1)
    hx1 = x2 - head * math.cos(ang - 0.42)
    hy1 = y2 - head * math.sin(ang - 0.42)
    hx2 = x2 - head * math.cos(ang + 0.42)
    hy2 = y2 - head * math.sin(ang + 0.42)
    return (
        f'  <line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
        f'stroke="{color}" stroke-width="{width}" stroke-linecap="round"/>\n'
        f'  <polygon points="{x2:.1f},{y2:.1f} {hx1:.1f},{hy1:.1f} {hx2:.1f},{hy2:.1f}" fill="{color}"/>'
    )


# ---------------------------------------------------------------------------
# Analytical Physics Models (Pure Stdlib)
# ---------------------------------------------------------------------------

def planck_B_lambda_um(lam_um: float, T: float) -> float:
    """Planck spectral radiance B_lambda(T) in W m^-2 sr^-1 um^-1."""
    lam = lam_um * 1e-6
    arg = (H_PLANCK * C_LIGHT) / (lam * K_BOLTZ * T)
    if arg > 700.0:
        return 0.0
    return (2.0 * H_PLANCK * C_LIGHT * C_LIGHT / (lam ** 5)) / math.expm1(arg) * 1e-6


def _smoothstep(x: float, x_min: float, x_max: float) -> float:
    t = max(0.0, min(1.0, (x - x_min) / (x_max - x_min)))
    return t * t * (3.0 - 2.0 * t)


def _drude(x: float, amp: float, x0: float, fwhm: float) -> float:
    g = fwhm / x0
    return amp / (1.0 + ((x / x0 - x0 / x) / g) ** 2)


def gordon23_ax_over_av(lam_um: float, rv: float) -> float:
    """Exact Gordon et al. (2023; ApJ 950, 86) optical + NIR extinction law A_lambda / A_V (0.33-3.5 um)."""
    x = 1.0 / lam_um

    opt_a_c = (-0.35848, 0.7122, 0.08746, -0.05403, 0.00674)
    opt_b_c = (0.12354, -2.68335, 2.01901, -0.39299, 0.03355)
    iss_a = ((0.03893, 2.288, 0.243), (0.02965, 2.054, 0.179), (0.01747, 1.587, 0.243))
    iss_b = ((0.18453, 2.288, 0.243), (0.19728, 2.054, 0.179), (0.1713, 1.587, 0.243))

    def eval_opt():
        a_val = sum(c * (x ** i) for i, c in enumerate(opt_a_c))
        b_val = sum(c * (x ** i) for i, c in enumerate(opt_b_c))
        for amp, x0, fw in iss_a:
            a_val += _drude(x, amp, x0, fw)
        for amp, x0, fw in iss_b:
            b_val += _drude(x, amp, x0, fw)
        return a_val, b_val

    def eval_ir():
        scale, alpha1, alpha2, swave, swidth = 0.38526, 1.68467, 0.78791, 4.30578, 4.78338
        pow1 = scale * (lam_um ** (-alpha1))
        norm_ratio = (swave ** (-alpha1)) / (swave ** (-alpha2))
        pow2 = scale * norm_ratio * (lam_um ** (-alpha2))
        w = _smoothstep(lam_um, swave - swidth / 2.0, swave + swidth / 2.0)
        a_val = pow1 * (1.0 - w) + pow2 * w
        b_val = -1.01251 * (x ** 1.06099)
        return a_val, b_val

    if lam_um < 0.9:
        a_val, b_val = eval_opt()
    elif lam_um > 1.1:
        a_val, b_val = eval_ir()
    else:
        oa, ob = eval_opt()
        ia, ib = eval_ir()
        w = _smoothstep(lam_um, 0.9, 1.1)
        a_val = (1.0 - w) * oa + w * ia
        b_val = (1.0 - w) * ob + w * ib

    return (a_val + b_val * (1.0 / rv - 1.0 / 3.1)) / 0.9854


# Exact Honaker et al. (2026; arXiv:2612.08216) Roman WFI AB color polynomials (M0=0, L0=10, T0=20)
HONAKER26 = {
    ("F106-F158", "field"): [2.5955e-1, -6.4194e-3, -5.2456e-3, 2.0748e-3, -1.3171e-4, 2.2977e-6],
    ("F158-F213", "field"): [-2.8611e-1, 4.0510e-2, -8.4937e-3, 1.6353e-3, -9.6747e-5, 1.7043e-6],
    ("F106-F158", "young"): [-1.6614, 3.3644e-1, -9.4534e-3],
    ("F158-F213", "young"): [-4.9909e-1, 6.7932e-2],
}


def eval_poly(coeffs, x: float) -> float:
    return sum(c * (x ** i) for i, c in enumerate(coeffs))


# ---------------------------------------------------------------------------
# Figure 1: Planck Blackbody Spectra, Roman 8-Filter Passbands & AB Reach
# ---------------------------------------------------------------------------

def plot_tutorial01():
    W, H = 860, 420
    elems = [
        f'  <text class="title" x="{W/2:.1f}" y="25" text-anchor="middle">'
        "Blackbody Radiation, Roman WFI Passbands, and AB Magnitude–Distance Reach</text>"
    ]

    # --- LEFT PANEL: Planck B_lambda(T) + Roman 8 filters ---
    l_ml, l_mt, l_pw, l_ph = 70, 56, 355, 294
    x_lo, x_hi = math.log10(0.15), math.log10(15.0)
    y_lo, y_hi = 1.0, 11.5

    def lx(lam_um):
        return l_ml + (math.log10(lam_um) - x_lo) / (x_hi - x_lo) * l_pw

    def ly(logB):
        return l_mt + l_ph - (logB - y_lo) / (y_hi - y_lo) * l_ph

    elems.append(
        f'  <text class="subtitle" x="{l_ml + l_pw/2:.1f}" y="46" text-anchor="middle">'
        f'Planck Radiance {tsub("B", "λ", "(T)")} and Roman WFI Filters</text>'
    )

    rx0, rx1 = lx(0.48), lx(2.30)
    elems.append(
        f'  <rect x="{rx0:.1f}" y="{l_mt}" width="{rx1-rx0:.1f}" height="{l_ph}" fill="#eff6ff" opacity="0.85"/>'
    )
    vx0, vx1 = lx(0.38), lx(0.70)
    elems.append(
        f'  <rect x="{vx0:.1f}" y="{l_mt}" width="{vx1-vx0:.1f}" height="{l_ph}" fill="#fef08a" opacity="0.32"/>'
    )

    for lam, lbl in ((0.2, "0.2"), (0.5, "0.5"), (1.0, "1"), (2.0, "2"), (5.0, "5"), (10.0, "10")):
        x = lx(lam)
        elems.append(f'  <line class="grid" x1="{x:.1f}" y1="{l_mt}" x2="{x:.1f}" y2="{l_mt+l_ph}"/>')
        elems.append(f'  <text class="tick" x="{x:.1f}" y="{l_mt+l_ph+15}" text-anchor="middle">{lbl}</text>')
    sup_y = {2: "10²", 4: "10⁴", 6: "10⁶", 8: "10⁸", 10: "10¹⁰"}
    for p in (2, 4, 6, 8, 10):
        y = ly(p)
        elems.append(f'  <line class="grid" x1="{l_ml}" y1="{y:.1f}" x2="{l_ml+l_pw}" y2="{y:.1f}"/>')
        elems.append(f'  <text class="tick" x="{l_ml-8}" y="{y+3.5:.1f}" text-anchor="end">{sup_y[p]}</text>')

    # Wien peak locus
    wien_pts = []
    for i in range(70):
        T = 10 ** (math.log10(600.0) + (math.log10(40000.0) - math.log10(600.0)) * i / 69.0)
        lam_pk = (B_WIEN / T) * 1e6
        val = planck_B_lambda_um(lam_pk, T)
        if val > 0:
            lg = math.log10(val)
            if 0.15 <= lam_pk <= 15.0 and y_lo <= lg <= y_hi:
                wien_pts.append((lx(lam_pk), ly(lg)))
    elems.append(polyline(wien_pts, LIGHT_GRAY, 1.5, "5,3"))

    curves = [
        (35000.0, BLUE, "35,000 K (O star)"),
        (5780.0, AMBER, "5,780 K (Sun)"),
        (3000.0, CORAL, "3,000 K (M dwarf)"),
        (1500.0, PURPLE, "1,500 K (Young PMO)"),
        (800.0, GREEN, "800 K (Inner disk)"),
    ]
    for T, col, _ in curves:
        pts = []
        for i in range(180):
            lam = 10 ** (x_lo + (x_hi - x_lo) * i / 179.0)
            val = planck_B_lambda_um(lam, T)
            if val > 0:
                lg = math.log10(val)
                if y_lo <= lg <= y_hi:
                    pts.append((lx(lam), ly(lg)))
        elems.append(polyline(pts, col, 2.2))

    # Roman 7 narrow/medium filter bars along bottom inside plot (drawn over curves with crisp pill label)
    roman_bands = [
        ("F062", 0.480, 0.760, "#ef4444"),
        ("F087", 0.760, 0.977, "#f97316"),
        ("F106", 0.927, 1.192, "#eab308"),
        ("F129", 1.131, 1.454, "#22c55e"),
        ("F158", 1.380, 1.774, "#0ea5e9"),
        ("F184", 1.683, 2.000, "#6366f1"),
        ("F213", 1.950, 2.300, "#9333ea"),
    ]
    bar_y = l_mt + l_ph - 31
    for idx, (fname, w0, w1, col) in enumerate(roman_bands):
        bx0, bx1 = lx(w0), lx(w1)
        by = bar_y - (idx % 2) * 9.5
        elems.append(
            f'  <rect x="{bx0:.1f}" y="{by:.1f}" width="{max(2.0, bx1-bx0):.1f}" height="7.0" '
            f'rx="1.5" fill="{col}" fill-opacity="0.80" stroke="{col}" stroke-width="0.6"/>'
        )
    fx0, fx1 = lx(0.927), lx(2.000)
    elems.append(
        f'  <line x1="{fx0:.1f}" y1="{l_mt+l_ph-18:.1f}" x2="{fx1:.1f}" y2="{l_mt+l_ph-18:.1f}" '
        f'stroke="{SLATE}" stroke-width="2.0"/>'
    )
    elems.append(
        pill_text((rx0 + rx1) / 2.0, l_mt + l_ph - 4.5, "Roman WFI (F062–F213 + F146)", "#1e3a8a", 154, h=12.5)
    )
    elems.append(
        f'  <text class="small" x="{(vx0+vx1)/2:.1f}" y="{l_mt+13:.1f}" text-anchor="middle" '
        'style="fill:#854d0e;font-weight:600">Vis</text>'
    )

    leg_items = [(col, "", lbl) for _, col, lbl in curves] + [(LIGHT_GRAY, "5,3", "Wien peak locus")]
    elems.extend(legend_box(l_ml + l_pw - 144, l_mt + 8, 138, leg_items, row_h=14.6))

    elems.append(f'  <rect class="axis" x="{l_ml}" y="{l_mt}" width="{l_pw}" height="{l_ph}"/>')
    elems.append(f'  <text class="label" x="{l_ml+l_pw/2:.1f}" y="{H-20}" text-anchor="middle">Wavelength λ (μm, log scale)</text>')
    elems.append(
        f'  <text class="label" x="19" y="{l_mt+l_ph/2:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 19 {l_mt+l_ph/2:.1f})">{tsub("B", "λ", " (W m⁻² sr⁻¹ μm⁻¹)")}</text>'
    )

    # --- RIGHT PANEL: Distance Modulus & Roman 5-sigma Reach vs Distance ---
    r_ml, r_mt, r_pw, r_ph = 502, 56, 336, 294
    d_lo, d_hi = math.log10(50.0), math.log10(5000.0)
    m_lo, m_hi = 10.0, 27.5

    def rx(d_pc):
        return r_ml + (math.log10(d_pc) - d_lo) / (d_hi - d_lo) * r_pw

    def ry(mag):
        return r_mt + (mag - m_lo) / (m_hi - m_lo) * r_ph

    elems.append(
        f'  <text class="subtitle" x="{r_ml + r_pw/2:.1f}" y="46" text-anchor="middle">'
        f'Apparent F213 Reach vs. Distance ({tsub("A", "K", " = 0")})</text>'
    )

    for d_val, lbl in ((100, "100"), (400, "400"), (1000, "1k"), (2350, "2.35k"), (5000, "5k")):
        x = rx(d_val)
        elems.append(f'  <line class="grid" x1="{x:.1f}" y1="{r_mt}" x2="{x:.1f}" y2="{r_mt+r_ph}"/>')
        elems.append(f'  <text class="tick" x="{x:.1f}" y="{r_mt+r_ph+15}" text-anchor="middle">{lbl}</text>')
    for m_val in (12, 15, 18, 21, 24, 27):
        y = ry(m_val)
        elems.append(f'  <line class="grid" x1="{r_ml}" y1="{y:.1f}" x2="{r_ml+r_pw}" y2="{y:.1f}"/>')
        elems.append(f'  <text class="tick" x="{r_ml-8}" y="{y+3.5:.1f}" text-anchor="end">{m_val}</text>')

    y_rom = ry(25.3)
    elems.append(
        f'  <rect x="{r_ml}" y="{y_rom:.1f}" width="{r_pw}" height="{r_mt+r_ph-y_rom:.1f}" fill="#f3f4f6" opacity="0.9"/>'
    )
    elems.append(f'  <line x1="{r_ml}" y1="{y_rom:.1f}" x2="{r_ml+r_pw}" y2="{y_rom:.1f}" stroke="{BLUE}" stroke-width="1.8" stroke-dasharray="6,3"/>')

    y_hawk = ry(20.8)
    elems.append(f'  <line x1="{r_ml}" y1="{y_hawk:.1f}" x2="{r_ml+r_pw}" y2="{y_hawk:.1f}" stroke="{SLATE}" stroke-width="1.4" stroke-dasharray="3,3"/>')

    for d_t, col in ((400.0, CORAL), (2350.0, PURPLE)):
        xt = rx(d_t)
        elems.append(f'  <line x1="{xt:.1f}" y1="{r_mt}" x2="{xt:.1f}" y2="{r_mt+r_ph}" stroke="{col}" stroke-width="1.3" stroke-dasharray="4,4" opacity="0.75"/>')

    tracks = [
        (5.5, AMBER, "1 M☉ young star (M = 5.5)"),
        (9.5, GREEN, "0.075 M☉ HBL (M = 9.5)"),
        (12.2, CORAL, "13 M_Jup DBL (M = 12.2)"),
        (15.0, PURPLE, "3 M_Jup PMO (M = 15.0)"),
    ]
    for M_abs, col, _ in tracks:
        pts = []
        for i in range(80):
            d = 10 ** (d_lo + (d_hi - d_lo) * i / 79.0)
            m_app = M_abs + 5.0 * math.log10(d / 10.0)
            if m_lo <= m_app <= m_hi:
                pts.append((rx(d), ry(m_app)))
        elems.append(polyline(pts, col, 2.2))

    # Crisp pill labels for depth limits (zero curve collision)
    elems.append(pill_text(r_ml + 8, y_rom + 13.0, "Roman F213 5σ ≈ 25.3 AB (~275 nJy)", BLUE, 186, anchor="start", h=12.5, fill="#f3f4f6"))
    elems.append(pill_text(r_ml + 6, y_hawk - 5.0, "VLT/HAWK-I ≈ 20.8 AB", SLATE, 114, anchor="start", bold=False, h=12.0))

    # Milestone markers
    px_ori, py_ori = rx(400.0), ry(15.0 + 5.0 * math.log10(40.0))
    elems.append(f'  <circle cx="{px_ori:.1f}" cy="{py_ori:.1f}" r="4.2" fill="{PURPLE}" stroke="#ffffff" stroke-width="1.2"/>')
    elems.append(pill_text(px_ori + 8, py_ori + 3.0, "Orion PMOs", PURPLE, 62, anchor="start", h=12.0))

    px_car, py_car = rx(2350.0), ry(9.5 + 5.0 * math.log10(235.0))
    elems.append(f'  <circle cx="{px_car:.1f}" cy="{py_car:.1f}" r="4.2" fill="{GREEN}" stroke="#ffffff" stroke-width="1.2"/>')
    elems.append(pill_text(px_car - 8, py_car - 7.0, "Carina VLM BDs", GREEN, 82, anchor="end", h=12.0))

    # Distance badges cleanly at top (non-overlapping)
    elems.append(pill_text(rx(400.0) - 5, r_mt + 13.0, "Orion (400 pc)", CORAL, 72, anchor="end", h=12.0))
    elems.append(pill_text(rx(2350.0) - 5, r_mt + 13.0, "Carina (2.35 kpc)", PURPLE, 88, anchor="end", h=12.0))

    r_leg = [
        (AMBER, "", "1 M☉ (M = 5.5)"),
        (GREEN, "", "0.075 M☉ HBL (M = 9.5)"),
        (CORAL, "", "13 M_Jup DBL (M = 12.2)"),
        (PURPLE, "", "3 M_Jup PMO (M = 15.0)"),
    ]
    elems.extend(legend_box(r_ml + r_pw - 156, r_mt + 22, 150, r_leg, row_h=14.6))

    elems.append(f'  <rect class="axis" x="{r_ml}" y="{r_mt}" width="{r_pw}" height="{r_ph}"/>')
    elems.append(f'  <text class="label" x="{r_ml+r_pw/2:.1f}" y="{H-20}" text-anchor="middle">Distance d (pc, log scale)</text>')
    elems.append(
        f'  <text class="label" x="{r_ml-40}" y="{r_mt+r_ph/2:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 {r_ml-40} {r_mt+r_ph/2:.1f})">Apparent Magnitude F213 (AB)</text>'
    )

    out = FIG_DIR / "tutorial01_planck_roman_filters_and_ab.svg"
    out.write_text(svg_wrap(W, H, "Planck blackbody spectra, Roman WFI passbands, and AB distance modulus reach", "\n".join(elems)), encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# Figure 2: PSF Profiles, Optimal Aperture SNR & Dark-Pillar Background2D Fix
# ---------------------------------------------------------------------------

def plot_tutorial02():
    W, H = 860, 420
    elems = [
        f'  <text class="title" x="{W/2:.1f}" y="25" text-anchor="middle">'
        "PSF Profiles, Background-Limited Aperture S/N Optimum, and Local Sky Subtraction</text>"
    ]

    # --- LEFT PANEL ---
    l_ml, l_mt, l_pw, l_ph = 64, 56, 355, 294
    x_lo, x_hi = 0.0, 2.0
    y_lo, y_hi = 0.0, 1.10

    def lx(u):
        return l_ml + (u - x_lo) / (x_hi - x_lo) * l_pw

    def ly(v):
        return l_mt + l_ph - (v - y_lo) / (y_hi - y_lo) * l_ph

    elems.append(
        f'  <text class="subtitle" x="{l_ml+l_pw/2:.1f}" y="46" text-anchor="middle">'
        "PSF Wings, Encircled Energy, and Optimal Aperture</text>"
    )

    for xv in (0.0, 0.5, 1.0, 1.5, 2.0):
        x = lx(xv)
        elems.append(f'  <line class="grid" x1="{x:.1f}" y1="{l_mt}" x2="{x:.1f}" y2="{l_mt+l_ph}"/>')
        elems.append(f'  <text class="tick" x="{x:.1f}" y="{l_mt+l_ph+15}" text-anchor="middle">{xv:.1f}</text>')
    for yv in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        y = ly(yv)
        elems.append(f'  <line class="grid" x1="{l_ml}" y1="{y:.1f}" x2="{l_ml+l_pw}" y2="{y:.1f}"/>')
        elems.append(f'  <text class="tick" x="{l_ml-8}" y="{y+3.5:.1f}" text-anchor="end">{yv:.1f}</text>')

    k4 = 4.0 * math.log(2.0)
    u_opt = 1.2564312086261697
    r_opt = math.sqrt(u_opt / k4)
    snr_peak = (1.0 - math.exp(-u_opt)) / r_opt
    beta_m = 2.5
    c_mof = (2.0 ** (1.0 / beta_m)) - 1.0

    pts_g, pts_m, pts_ee, pts_snr = [], [], [], []
    for i in range(200):
        r = 0.005 + (x_hi - 0.005) * i / 199.0
        g_val = math.exp(-k4 * r * r)
        m_val = (1.0 + c_mof * (2.0 * r) ** 2) ** (-beta_m)
        ee_val = 1.0 - g_val
        snr_val = (ee_val / r) / snr_peak
        pts_g.append((lx(r), ly(g_val)))
        pts_m.append((lx(r), ly(m_val)))
        pts_ee.append((lx(r), ly(ee_val)))
        pts_snr.append((lx(r), ly(snr_val)))

    elems.append(polyline(pts_m, CYAN, 1.8, "4,3"))
    elems.append(polyline(pts_g, BLUE, 2.1))
    elems.append(polyline(pts_ee, GREEN, 2.0, "6,3"))
    elems.append(polyline(pts_snr, CORAL, 2.6))

    x_opt = lx(r_opt)
    ee_opt = 1.0 - math.exp(-u_opt)
    elems.append(f'  <line x1="{x_opt:.1f}" y1="{ly(1.0):.1f}" x2="{x_opt:.1f}" y2="{l_mt+l_ph}" stroke="{CORAL}" stroke-width="1.3" stroke-dasharray="4,3"/>')
    elems.append(f'  <circle cx="{x_opt:.1f}" cy="{ly(1.0):.1f}" r="4.2" fill="{CORAL}" stroke="#ffffff" stroke-width="1.2"/>')
    elems.append(f'  <circle cx="{x_opt:.1f}" cy="{ly(ee_opt):.1f}" r="3.6" fill="{GREEN}" stroke="#ffffff" stroke-width="1.1"/>')
    elems.append(f'  <text class="note" x="{x_opt+7:.1f}" y="{ly(1.01):.1f}" style="fill:{CORAL}">{tsub("R", "opt", " = 0.673 FWHM")}</text>')
    elems.append(f'  <text class="small" x="{x_opt+7:.1f}" y="{ly(ee_opt)+12:.1f}" style="fill:{GREEN};font-weight:600">{tsub("E(R", "opt", ") = 71.5%")}</text>')

    l_leg = [
        (CORAL, "", "Bkg-limited S/N / S/N_max"),
        (GREEN, "6,3", f'Encircled energy {tsub("E", "G", "(R)")}'),
        (BLUE, "", "Gaussian PSF I(R)/I(0)"),
        (CYAN, "4,3", "Moffat PSF (β = 2.5)"),
    ]
    elems.extend(legend_box(l_ml + l_pw - 166, l_mt + l_ph - 78, 160, l_leg, row_h=14.8))

    elems.append(f'  <rect class="axis" x="{l_ml}" y="{l_mt}" width="{l_pw}" height="{l_ph}"/>')
    elems.append(f'  <text class="label" x="{l_ml+l_pw/2:.1f}" y="{H-20}" text-anchor="middle">Aperture Radius R / FWHM</text>')
    elems.append(
        f'  <text class="label" x="19" y="{l_mt+l_ph/2:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 19 {l_mt+l_ph/2:.1f})">Normalized Amplitude / Fraction</text>'
    )

    # --- RIGHT PANEL: Dark-Pillar PDR Background2D Over-Subtraction vs Local Annulus ---
    r_ml, r_mt, r_pw, r_ph = 492, 56, 346, 294
    px_lo, px_hi = -35.0, 35.0
    sb_lo, sb_hi = 0.0, 50.0

    def rx(px):
        return r_ml + (px - px_lo) / (px_hi - px_lo) * r_pw

    def ry(sb):
        return r_mt + r_ph - (sb - sb_lo) / (sb_hi - sb_lo) * r_ph

    elems.append(
        f'  <text class="subtitle" x="{r_ml+r_pw/2:.1f}" y="46" text-anchor="middle">'
        "PDR / Dark-Pillar Sky Estimation (Carina F184)</text>"
    )

    for xv in (-30, -20, -10, 0, 10, 20, 30):
        x = rx(xv)
        elems.append(f'  <line class="grid" x1="{x:.1f}" y1="{r_mt}" x2="{x:.1f}" y2="{r_mt+r_ph}"/>')
        elems.append(f'  <text class="tick" x="{x:.1f}" y="{r_mt+r_ph+15}" text-anchor="middle">{xv}</text>')
    for yv in (0, 10, 20, 30, 40, 50):
        y = ry(yv)
        elems.append(f'  <line class="grid" x1="{r_ml}" y1="{y:.1f}" x2="{r_ml+r_pw}" y2="{y:.1f}"/>')
        elems.append(f'  <text class="tick" x="{r_ml-8}" y="{y+3.5:.1f}" text-anchor="end">{yv}</text>')

    elems.append(
        f'  <rect x="{rx(-3.5):.1f}" y="{r_mt}" width="{rx(3.5)-rx(-3.5):.1f}" height="{r_ph}" fill="#fef3c7" opacity="0.72"/>'
    )
    for a0, a1 in ((-12.0, -8.0), (8.0, 12.0)):
        elems.append(
            f'  <rect x="{rx(a0):.1f}" y="{r_mt}" width="{rx(a1)-rx(a0):.1f}" height="{r_ph}" fill="#dbeafe" opacity="0.65"/>'
        )

    def neb_true(x):
        left_pdr = 34.0 / (1.0 + math.exp((x + 17.5) / 2.2))
        right_pdr = 24.0 / (1.0 + math.exp(-(x - 19.5) / 2.6))
        return 4.8 + left_pdr + right_pdr

    def star_prof(x):
        return 11.5 * math.exp(-0.5 * (x / 1.8) ** 2)

    def bkg_coarse(x):
        acc = 0.0
        wsum = 0.0
        for k in range(-18, 19):
            w = math.exp(-0.5 * (k / 11.0) ** 2)
            acc += w * neb_true(x + k)
            wsum += w
        return acc / wsum

    pts_obs, pts_coarse = [], []
    for i in range(220):
        xv = px_lo + (px_hi - px_lo) * i / 219.0
        pts_obs.append((rx(xv), ry(neb_true(xv) + star_prof(xv))))
        pts_coarse.append((rx(xv), ry(bkg_coarse(xv))))

    bias_poly = []
    for i in range(40):
        xv = -8.0 + 16.0 * i / 39.0
        bias_poly.append((rx(xv), ry(bkg_coarse(xv))))
    for i in range(39, -1, -1):
        xv = -8.0 + 16.0 * i / 39.0
        bias_poly.append((rx(xv), ry(neb_true(xv))))
    elems.append(polygon(bias_poly, "#fecaca", 0.55))

    elems.append(polyline(pts_obs, AXIS, 2.2))
    elems.append(polyline(pts_coarse, CRIMSON, 2.2, "6,3"))

    local_bkg = 0.5 * (neb_true(-10.0) + neb_true(10.0))
    elems.append(
        f'  <line x1="{rx(-12.0):.1f}" y1="{ry(local_bkg):.1f}" x2="{rx(12.0):.1f}" y2="{ry(local_bkg):.1f}" '
        f'stroke="{BLUE}" stroke-width="2.5"/>'
    )

    # Clean non-overlapping callouts well below top-right legend
    elems.append(f'  <text class="small" x="{rx(-25.5):.1f}" y="{ry(42.5):.1f}" text-anchor="middle" style="fill:{SLATE};font-weight:600">Bright Paα PDR</text>')
    elems.append(pill_text(rx(0.0), ry(18.5), f'{tsub("r", "ap", " = 3.5 px")}', "#92400e", 58, h=12.5, fill="#fef3c7"))
    elems.append(pill_text(rx(10.0), ry(24.5), "Annulus", BLUE, 44, h=12.0, fill="#dbeafe"))
    elems.append(pill_text(rx(10.0), ry(21.4), "8–12 px", BLUE, 44, bold=False, h=11.5, fill="#dbeafe"))

    bx = rx(-5.5)
    elems.append(f'  <line x1="{bx:.1f}" y1="{ry(bkg_coarse(-5.5)):.1f}" x2="{bx:.1f}" y2="{ry(neb_true(-5.5)):.1f}" stroke="{CRIMSON}" stroke-width="2.0"/>')
    elems.append(
        pill_text(rx(0.0), ry(1.6), "Coarse mesh over-subtracts pillar by +0.3–0.8 mag", CRIMSON, 244, h=12.5)
    )

    # Legend cleanly in upper right (x = 0..+35, y = 37..49)
    r_leg = [
        (AXIS, "", "Observed F184 (nebula + star)"),
        (CRIMSON, "6,3", "Coarse Background2D mesh"),
        (BLUE, "", "Local annulus sky (unbiased)"),
    ]
    elems.extend(legend_box(r_ml + r_pw - 178, r_mt + 6, 172, r_leg, row_h=14.6))

    elems.append(f'  <rect class="axis" x="{r_ml}" y="{r_mt}" width="{r_pw}" height="{r_ph}"/>')
    elems.append(f'  <text class="label" x="{r_ml+r_pw/2:.1f}" y="{H-20}" text-anchor="middle">Offset Across Pillar (L3 pixels, 0.055″/px)</text>')
    elems.append(
        f'  <text class="label" x="{r_ml-38}" y="{r_mt+r_ph/2:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 {r_ml-38} {r_mt+r_ph/2:.1f})">Surface Brightness (MJy sr⁻¹)</text>'
    )

    out = FIG_DIR / "tutorial02_psf_aperture_snr_and_background.svg"
    out.write_text(svg_wrap(W, H, "PSF profiles, optimal aperture SNR, and local sky subtraction across a dark pillar", "\n".join(elems)), encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# Figure 3: Dust Extinction Laws (Gordon+2023 R_V=3.1 vs 5.4) & Color Slopes
# ---------------------------------------------------------------------------

def plot_tutorial03():
    W, H = 860, 420
    elems = [
        f'  <text class="title" x="{W/2:.1f}" y="25" text-anchor="middle">'
        f'Interstellar Dust Extinction Laws ({tsub("R", "V", "")} Grain Growth) and Optical–NIR Reddening Slopes</text>'
    ]

    # --- LEFT PANEL ---
    l_ml, l_mt, l_pw, l_ph = 64, 56, 360, 294
    x_lo, x_hi = 0.35, 2.35
    y_lo, y_hi = 0.0, 1.65

    def lx(lam):
        return l_ml + (lam - x_lo) / (x_hi - x_lo) * l_pw

    def ly(val):
        return l_mt + l_ph - (val - y_lo) / (y_hi - y_lo) * l_ph

    elems.append(
        f'  <text class="subtitle" x="{l_ml+l_pw/2:.1f}" y="46" text-anchor="middle">'
        f'Gordon et al. (2023) Extinction Curve {tsub("A", "λ", "")} / {tsub("A", "V", "")}</text>'
    )

    for xv in (0.5, 1.0, 1.5, 2.0):
        x = lx(xv)
        elems.append(f'  <line class="grid" x1="{x:.1f}" y1="{l_mt}" x2="{x:.1f}" y2="{l_mt+l_ph}"/>')
        elems.append(f'  <text class="tick" x="{x:.1f}" y="{l_mt+l_ph+15}" text-anchor="middle">{xv:.1f}</text>')
    for yv in (0.0, 0.4, 0.8, 1.0, 1.2, 1.6):
        y = ly(yv)
        elems.append(f'  <line class="grid" x1="{l_ml}" y1="{y:.1f}" x2="{l_ml+l_pw}" y2="{y:.1f}"/>')
        elems.append(f'  <text class="tick" x="{l_ml-8}" y="{y+3.5:.1f}" text-anchor="end">{yv:.1f}</text>')

    pts_ray, pts_nir, pts_31, pts_54 = [], [], [], []
    for i in range(200):
        lam = 0.38 + (2.30 - 0.38) * i / 199.0
        a31 = gordon23_ax_over_av(lam, 3.1)
        a54 = gordon23_ax_over_av(lam, 5.4)
        if y_lo <= a31 <= y_hi:
            pts_31.append((lx(lam), ly(a31)))
        if y_lo <= a54 <= y_hi:
            pts_54.append((lx(lam), ly(a54)))
        ray = (lam / 0.55) ** (-4.0)
        if 0.48 <= lam <= 1.2 and y_lo <= ray <= y_hi:
            pts_ray.append((lx(lam), ly(ray)))
        if 1.00 <= lam <= 2.30:
            nir_pl = gordon23_ax_over_av(1.293, 3.1) * ((lam / 1.293) ** (-1.90))
            pts_nir.append((lx(lam), ly(nir_pl)))

    elems.append(polyline(pts_ray, LIGHT_GRAY, 1.5, "2,3"))
    elems.append(polyline(pts_nir, GREEN, 1.9, "5,3"))
    elems.append(polyline(pts_31, BLUE, 2.5))
    elems.append(polyline(pts_54, CORAL, 2.5))

    elems.append(f'  <circle cx="{lx(0.55):.1f}" cy="{ly(1.0):.1f}" r="4.0" fill="#111827" stroke="#ffffff" stroke-width="1.2"/>')
    elems.append(f'  <text class="small" x="{lx(0.55)+6:.1f}" y="{ly(1.0)-5:.1f}" style="fill:#111827;font-weight:600">V (0.55 μm)</text>')

    roman_waves = [
        ("062", 0.620), ("087", 0.869), ("106", 1.060),
        ("129", 1.293), ("158", 1.577), ("184", 1.842), ("213", 2.125),
    ]
    for tag, w in roman_waves:
        x = lx(w)
        y31 = ly(gordon23_ax_over_av(w, 3.1))
        y54 = ly(gordon23_ax_over_av(w, 5.4))
        elems.append(f'  <line x1="{x:.1f}" y1="{l_mt+l_ph}" x2="{x:.1f}" y2="{l_mt+l_ph-6}" stroke="{SLATE}" stroke-width="1.1"/>')
        elems.append(f'  <circle cx="{x:.1f}" cy="{y31:.1f}" r="2.8" fill="{BLUE}" stroke="#ffffff" stroke-width="0.7"/>')
        elems.append(f'  <circle cx="{x:.1f}" cy="{y54:.1f}" r="2.8" fill="{CORAL}" stroke="#ffffff" stroke-width="0.7"/>')
        if tag in ("062", "106", "158", "213"):
            elems.append(f'  <text class="small" x="{x:.1f}" y="{l_mt+l_ph-9:.1f}" text-anchor="middle" style="fill:{SLATE}">F{tag}</text>')

    l_leg = [
        (BLUE, "", f'{tsub("R", "V", " = 3.1 (Carina: 3.05 ± 0.21)")}'),
        (CORAL, "", f'{tsub("R", "V", " = 5.4 (Orion M42: 5.39)")}'),
        (GREEN, "5,3", "NIR λ⁻¹·⁹⁰ power law"),
        (LIGHT_GRAY, "2,3", "Rayleigh λ⁻⁴ (a ≪ λ)"),
    ]
    elems.extend(legend_box(l_ml + l_pw - 186, l_mt + 8, 180, l_leg, row_h=14.8))

    elems.append(f'  <rect class="axis" x="{l_ml}" y="{l_mt}" width="{l_pw}" height="{l_ph}"/>')
    elems.append(f'  <text class="label" x="{l_ml+l_pw/2:.1f}" y="{H-20}" text-anchor="middle">Wavelength λ (μm)</text>')
    elems.append(
        f'  <text class="label" x="19" y="{l_mt+l_ph/2:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 19 {l_mt+l_ph/2:.1f})">{tsub("A", "λ", "")} / {tsub("A", "V", "")}</text>'
    )

    # --- RIGHT PANEL ---
    r_ml, r_mt, r_pw, r_ph = 496, 56, 342, 294
    cx_lo, cx_hi = 0.0, 2.2
    cy_lo, cy_hi = 0.0, 4.3

    def rx(c):
        return r_ml + (c - cx_lo) / (cx_hi - cx_lo) * r_pw

    def ry(c):
        return r_mt + r_ph - (c - cy_lo) / (cy_hi - cy_lo) * r_ph

    elems.append(
        f'  <text class="subtitle" x="{r_ml+r_pw/2:.1f}" y="46" text-anchor="middle">'
        "Reddening Slope Separation &amp; Malmquist Bias</text>"
    )

    for xv in (0.0, 0.5, 1.0, 1.5, 2.0):
        x = rx(xv)
        elems.append(f'  <line class="grid" x1="{x:.1f}" y1="{r_mt}" x2="{x:.1f}" y2="{r_mt+r_ph}"/>')
        elems.append(f'  <text class="tick" x="{x:.1f}" y="{r_mt+r_ph+15}" text-anchor="middle">{xv:.1f}</text>')
    for yv in (0.0, 1.0, 2.0, 3.0, 4.0):
        y = ry(yv)
        elems.append(f'  <line class="grid" x1="{r_ml}" y1="{y:.1f}" x2="{r_ml+r_pw}" y2="{y:.1f}"/>')
        elems.append(f'  <text class="tick" x="{r_ml-8}" y="{y+3.5:.1f}" text-anchor="end">{yv:.1f}</text>')

    y_ceil = ry(3.15)
    elems.append(f'  <rect x="{r_ml}" y="{r_mt}" width="{r_pw}" height="{y_ceil - r_mt:.1f}" fill="#fee2e2" opacity="0.55"/>')
    elems.append(f'  <line x1="{r_ml}" y1="{y_ceil:.1f}" x2="{r_ml+r_pw}" y2="{y_ceil:.1f}" stroke="{CRIMSON}" stroke-width="1.3" stroke-dasharray="4,3"/>')
    elems.append(f'  <text class="small" x="{r_ml+8}" y="{r_mt+15}" style="fill:{CRIMSON};font-weight:600">Optical F062 dropout ceiling (Malmquist cut)</text>')

    x0, y0 = 0.08, 0.42
    s31_band = 1.84
    s54_band = 1.18
    s_biased = 1.43

    elems.append(arrow_line(rx(x0), ry(y0), rx(x0 + 1.80), ry(y0 + s31_band * 1.80), BLUE, 2.5, 8.0))
    elems.append(arrow_line(rx(x0), ry(y0), rx(x0 + 1.98), ry(y0 + s54_band * 1.98), CORAL, 2.5, 8.0))
    elems.append(polyline([(rx(x0), ry(y0)), (rx(x0 + 1.88), ry(y0 + s_biased * 1.88))], AMBER, 2.0, "6,3"))

    for av in (5.0, 10.0):
        dx = 0.144 * av
        dy = s31_band * dx
        elems.append(f'  <circle cx="{rx(x0+dx):.1f}" cy="{ry(y0+dy):.1f}" r="3.5" fill="{BLUE}" stroke="#ffffff" stroke-width="1"/>')
        elems.append(
            f'  <text class="small" x="{rx(x0+dx)-7:.1f}" y="{ry(y0+dy)-6:.1f}" text-anchor="end" '
            f'style="fill:{BLUE};font-weight:600">{tsub("A", "V", f" = {int(av)}")}</text>'
        )

    elems.append(f'  <circle cx="{rx(x0):.1f}" cy="{ry(y0):.1f}" r="4.2" fill="#111827" stroke="#ffffff" stroke-width="1.2"/>')
    elems.append(f'  <text class="small" x="{rx(x0)+7:.1f}" y="{ry(y0)+12:.1f}" style="fill:#111827">Intrinsic {tsub("c", "0")}</text>')

    # Non-overlapping slope callouts with pill backings
    elems.append(pill_text(rx(1.70), ry(3.75), f'{tsub("R", "V", " = 3.1 (slope 1.84)")}', BLUE, 108, anchor="end", fill="#fee2e2"))
    elems.append(pill_text(rx(2.15), ry(2.86), "Naive biased fit (1.43)", AMBER, 114, anchor="end"))
    elems.append(pill_text(rx(2.15), ry(2.15), f'{tsub("R", "V", " = 5.4 (slope 1.18)")}', CORAL, 108, anchor="end"))

    elems.append(
        f'  <rect x="{r_ml+118:.1f}" y="{r_mt+r_ph-54:.1f}" width="216" height="46" rx="4" '
        'fill="#f8fafc" stroke="#cbd5e1" stroke-width="0.9"/>'
    )
    elems.append(f'  <text class="small" x="{r_ml+126:.1f}" y="{r_mt+r_ph-37:.1f}" style="fill:#1f2937;font-weight:600">Why Spatial NICER Fixes Bias:</text>')
    elems.append(f'  <text class="small" x="{r_ml+126:.1f}" y="{r_mt+r_ph-23:.1f}" style="fill:#475569">Grouping bright (&gt;95% complete) stars</text>')
    elems.append(f'  <text class="small" x="{r_ml+126:.1f}" y="{r_mt+r_ph-12:.1f}" style="fill:#475569">by cloud A_V removes dilution &amp; cutoff.</text>')

    elems.append(f'  <rect class="axis" x="{r_ml}" y="{r_mt}" width="{r_pw}" height="{r_ph}"/>')
    elems.append(f'  <text class="label" x="{r_ml+r_pw/2:.1f}" y="{H-20}" text-anchor="middle">Near-IR Color F129 − F213 (AB mag)</text>')
    elems.append(
        f'  <text class="label" x="{r_ml-38}" y="{r_mt+r_ph/2:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 {r_ml-38} {r_mt+r_ph/2:.1f})">Optical Color F062 − F087 (AB mag)</text>'
    )

    out = FIG_DIR / "tutorial03_dust_mie_rv_and_extinction_curves.svg"
    out.write_text(svg_wrap(W, H, "Gordon 2023 extinction laws for Rv 3.1 vs 5.4 and color-color reddening slopes", "\n".join(elems)), encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# Figure 4: YSO SED Classes (I/II/III) & Expanding H II Cavity / Triggered SF
# ---------------------------------------------------------------------------

def plot_tutorial04():
    W, H = 860, 420
    elems = [
        f'  <text class="title" x="{W/2:.1f}" y="25" text-anchor="middle">'
        "Young Stellar Object (YSO) Spectral Classes and Expanding H II-Region Feedback</text>"
    ]

    # --- LEFT PANEL ---
    l_ml, l_mt, l_pw, l_ph = 64, 56, 355, 294
    x_lo, x_hi = math.log10(0.40), math.log10(60.0)
    y_lo, y_hi = -2.4, 0.85

    def lx(lam):
        return l_ml + (math.log10(lam) - x_lo) / (x_hi - x_lo) * l_pw

    def ly(v):
        return l_mt + l_ph - (v - y_lo) / (y_hi - y_lo) * l_ph

    elems.append(
        f'  <text class="subtitle" x="{l_ml+l_pw/2:.1f}" y="46" text-anchor="middle">'
        f'Protostellar SED Evolution (log λ{tsub("F", "λ", ")")}</text>'
    )

    elems.append(f'  <rect x="{lx(0.48):.1f}" y="{l_mt}" width="{lx(2.30)-lx(0.48):.1f}" height="{l_ph}" fill="#eff6ff" opacity="0.9"/>')
    elems.append(f'  <rect x="{lx(3.4):.1f}" y="{l_mt}" width="{lx(24.0)-lx(3.4):.1f}" height="{l_ph}" fill="#fef9c3" opacity="0.45"/>')
    elems.append(f'  <text class="small" x="{(lx(0.48)+lx(2.30))/2:.1f}" y="{l_mt+14}" text-anchor="middle" style="fill:{BLUE};font-weight:600">Roman WFI</text>')
    elems.append(f'  <text class="small" x="{(lx(3.4)+lx(24.0))/2:.1f}" y="{l_mt+14}" text-anchor="middle" style="fill:#854d0e;font-weight:600">Spitzer / WISE</text>')

    for lam, lbl in ((0.5, "0.5"), (1.0, "1"), (2.0, "2"), (5.0, "5"), (10.0, "10"), (30.0, "30")):
        x = lx(lam)
        elems.append(f'  <line class="grid" x1="{x:.1f}" y1="{l_mt}" x2="{x:.1f}" y2="{l_mt+l_ph}"/>')
        elems.append(f'  <text class="tick" x="{x:.1f}" y="{l_mt+l_ph+15}" text-anchor="middle">{lbl}</text>')
    for yv in (-2.0, -1.0, 0.0):
        y = ly(yv)
        elems.append(f'  <line class="grid" x1="{l_ml}" y1="{y:.1f}" x2="{l_ml+l_pw}" y2="{y:.1f}"/>')
        elems.append(f'  <text class="tick" x="{l_ml-8}" y="{y+3.5:.1f}" text-anchor="end">{yv:.0f}</text>')

    def lam_bb(lam_um, T):
        return lam_um * planck_B_lambda_um(lam_um, T)

    pk_star = max(lam_bb(10 ** (x_lo + (x_hi - x_lo) * i / 120.0), 4000.0) for i in range(121))
    r_grid = [10 ** (2.6 * j / 49.0) for j in range(50)]

    def disk_sed(lam_um, q=0.60):
        total = 0.0
        for j in range(len(r_grid) - 1):
            r_mid = math.sqrt(r_grid[j] * r_grid[j + 1])
            dr = r_grid[j + 1] - r_grid[j]
            T_r = 1400.0 * (r_mid ** (-q))
            total += lam_bb(lam_um, T_r) * r_mid * dr
        return total

    pk_disk = max(disk_sed(10 ** (x_lo + (x_hi - x_lo) * i / 120.0)) for i in range(121))
    pk_env = max(lam_bb(10 ** (x_lo + (x_hi - x_lo) * i / 120.0), 115.0) for i in range(121))
    pk_warm = max(lam_bb(10 ** (x_lo + (x_hi - x_lo) * i / 120.0), 550.0) for i in range(121))

    pts_c3, pts_c2, pts_c1, pts_disk_only = [], [], [], []
    for i in range(180):
        lam = 10 ** (x_lo + (x_hi - x_lo) * i / 179.0)
        f_star = lam_bb(lam, 4000.0) / pk_star
        f_disk = 0.38 * (disk_sed(lam) / pk_disk)
        f_c3 = f_star
        f_c2 = f_star + f_disk
        ax_av = gordon23_ax_over_av(lam, 3.1) if lam <= 2.5 else 0.11 * ((lam / 2.125) ** (-1.4))
        att = 10.0 ** (-0.4 * 12.0 * ax_av)
        f_c1 = 1.4 * f_c2 * att + 0.55 * (lam_bb(lam, 550.0) / pk_warm) + 2.2 * (lam_bb(lam, 115.0) / pk_env)
        for val, arr in ((f_c3, pts_c3), (f_c2, pts_c2), (f_c1, pts_c1), (f_disk, pts_disk_only)):
            if val > 0:
                lg = math.log10(val)
                if y_lo <= lg <= y_hi:
                    arr.append((lx(lam), ly(lg)))

    elems.append(polyline(pts_disk_only, GREEN, 1.5, "3,3", opacity=0.75))
    elems.append(polyline(pts_c3, BLUE, 2.2))
    elems.append(polyline(pts_c2, GREEN, 2.4))
    elems.append(polyline(pts_c1, CORAL, 2.5))

    x_k = lx(2.125)
    f_s_k = lam_bb(2.125, 4000.0) / pk_star
    f_c2_k = f_s_k + 0.38 * (disk_sed(2.125) / pk_disk)
    y_bot_k = ly(math.log10(f_s_k))
    y_top_k = ly(math.log10(f_c2_k))
    elems.append(arrow_line(x_k, y_bot_k - 1, x_k, y_top_k + 1, PURPLE, 1.8, 5.5))
    elems.append(pill_text(x_k + 6, y_top_k - 10, "F213 disk excess", PURPLE, 84, anchor="start", h=12.5))

    l_leg = [
        (CORAL, "", "Class I (envelope, α > +0.3)"),
        (GREEN, "", "Class II (star + disk)"),
        (GREEN, "3,3", f'Disk alone (T ∝ {tsup("r", "−q", ")") }'),
        (BLUE, "", "Class III (photosphere)"),
    ]
    elems.extend(legend_box(l_ml + 8, l_mt + l_ph - 76, 156, l_leg, row_h=14.8))

    elems.append(f'  <rect class="axis" x="{l_ml}" y="{l_mt}" width="{l_pw}" height="{l_ph}"/>')
    elems.append(f'  <text class="label" x="{l_ml+l_pw/2:.1f}" y="{H-20}" text-anchor="middle">Wavelength λ (μm, log scale)</text>')
    elems.append(
        f'  <text class="label" x="19" y="{l_mt+l_ph/2:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 19 {l_mt+l_ph/2:.1f})">Relative log₁₀(λ {tsub("F", "λ", ")")}</text>'
    )

    # --- RIGHT PANEL ---
    r_ml, r_mt, r_pw, r_ph = 454, 56, 386, 294
    elems.append(
        f'  <text class="subtitle" x="{r_ml+r_pw/2:.1f}" y="46" text-anchor="middle">'
        "H II Feedback: Photoevaporation vs. Triggered Collapse</text>"
    )

    x_pdr = r_ml + 170
    x_sh = r_ml + 188
    x_cl = r_ml + 286

    elems.append(f'  <rect x="{r_ml}" y="{r_mt}" width="{x_pdr-r_ml}" height="{r_ph}" fill="#eff6ff"/>')
    elems.append(f'  <rect x="{x_pdr}" y="{r_mt}" width="{x_sh-x_pdr}" height="{r_ph}" fill="#fde68a"/>')
    elems.append(f'  <rect x="{x_sh}" y="{r_mt}" width="{x_cl-x_sh}" height="{r_ph}" fill="#fed7aa"/>')
    elems.append(f'  <rect x="{x_cl}" y="{r_mt}" width="{r_ml+r_pw-x_cl}" height="{r_ph}" fill="#e2e8f0"/>')

    elems.append(f'  <text class="note" x="{r_ml+85}" y="{r_mt+17}" text-anchor="middle" style="fill:{BLUE}">H II Cavity (T ≈ 10⁴ K)</text>')
    elems.append(f'  <text class="small" x="{r_ml+85}" y="{r_mt+30}" text-anchor="middle" style="fill:{SLATE}">{tsub("d", "front", " &lt; 0")}</text>')
    elems.append(f'  <text class="note" x="{(x_sh+x_cl)/2:.1f}" y="{r_mt+17}" text-anchor="middle" style="fill:{CORAL}">Compressed Rim</text>')
    elems.append(f'  <text class="small" x="{(x_sh+x_cl)/2:.1f}" y="{r_mt+30}" text-anchor="middle" style="fill:#9a3412">0 to +0.9 pc</text>')
    elems.append(f'  <text class="note" x="{(x_cl+r_ml+r_pw)/2:.1f}" y="{r_mt+17}" text-anchor="middle" style="fill:#334155">Cold Cloud</text>')
    elems.append(f'  <text class="small" x="{(x_cl+r_ml+r_pw)/2:.1f}" y="{r_mt+30}" text-anchor="middle" style="fill:{SLATE}">T ≈ 15 K</text>')

    sx, sy = r_ml + 32, r_mt + 132
    elems.append(f'  <circle cx="{sx}" cy="{sy}" r="16" fill="#bfdbfe" opacity="0.7"/>')
    elems.append(f'  <circle cx="{sx}" cy="{sy}" r="8.5" fill="{BLUE}" stroke="#ffffff" stroke-width="1.5"/>')
    elems.append(f'  <text class="note" x="{sx}" y="{sy+28}" text-anchor="middle" style="fill:{BLUE}">O Star</text>')
    elems.append(f'  <text class="small" x="{sx}" y="{sy+40}" text-anchor="middle" style="fill:{SLATE}">θ¹ Ori C /</text>')
    elems.append(f'  <text class="small" x="{sx}" y="{sy+51}" text-anchor="middle" style="fill:{SLATE}">HD 92206</text>')

    # Two clean UV radiation arrows ABOVE the proplyd so zero arrows cross text!
    elems.append(arrow_line(sx + 20, sy - 18, x_pdr - 10, sy - 58, CYAN, 1.6, 6.0))
    elems.append(arrow_line(sx + 22, sy, x_pdr - 10, sy - 10, CYAN, 1.6, 6.0))
    elems.append(f'  <text class="small" x="{r_ml+108}" y="{sy-56}" text-anchor="middle" style="fill:{CYAN};font-weight:600">EUV + FUV photons</text>')

    # Evaporating Proplyd cleanly below the arrows
    px, py = r_ml + 114, sy + 26
    elems.append(f'  <path d="M {px-10:.1f},{py:.1f} Q {px-10:.1f},{py-9:.1f} {px+14:.1f},{py-4:.1f} L {px+14:.1f},{py+4:.1f} Q {px-10:.1f},{py+9:.1f} {px-10:.1f},{py:.1f} Z" fill="#93c5fd" stroke="{BLUE}" stroke-width="1.2"/>')
    elems.append(f'  <circle cx="{px-2:.1f}" cy="{py:.1f}" r="2.6" fill="#1e293b"/>')
    elems.append(f'  <text class="small" x="{px+2:.1f}" y="{py+20:.1f}" text-anchor="middle" style="fill:{BLUE};font-weight:600">Proplyd</text>')
    elems.append(f'  <text class="small" x="{px+2:.1f}" y="{py+32:.1f}" text-anchor="middle" style="fill:{SLATE}">Orion disk loss</text>')
    elems.append(f'  <text class="small" x="{px+2:.1f}" y="{py+43:.1f}" text-anchor="middle" style="fill:{SLATE}">(33.6% → 9.1%)</text>')

    elems.append(f'  <line x1="{x_pdr}" y1="{r_mt}" x2="{x_pdr}" y2="{r_mt+r_ph}" stroke="{AMBER}" stroke-width="2.0"/>')
    elems.append(f'  <line x1="{x_sh}" y1="{r_mt}" x2="{x_sh}" y2="{r_mt+r_ph}" stroke="{CORAL}" stroke-width="1.6" stroke-dasharray="4,3"/>')
    elems.append(
        f'  <text class="small" x="{(x_pdr+x_sh)/2+3:.1f}" y="{r_mt+144}" text-anchor="middle" '
        f'transform="rotate(-90 {(x_pdr+x_sh)/2+3:.1f} {r_mt+144})" style="fill:#92400e;font-weight:600">'
        "PDR Wall (Hα · Paα · H₂)</text>"
    )

    for cx_p, cy_p in ((x_sh + 30, r_mt + 96), (x_sh + 68, r_mt + 144), (x_sh + 38, r_mt + 190)):
        elems.append(f'  <circle cx="{cx_p}" cy="{cy_p}" r="8.0" fill="#fca5a5" opacity="0.75"/>')
        elems.append(f'  <circle cx="{cx_p}" cy="{cy_p}" r="3.5" fill="{CRIMSON}" stroke="#ffffff" stroke-width="0.9"/>')
    jx, jy = x_sh + 30, r_mt + 96
    elems.append(arrow_line(jx - 4, jy - 8, jx - 14, jy - 26, PURPLE, 1.6, 5.5))
    elems.append(arrow_line(jx + 4, jy + 8, jx + 14, jy + 26, PURPLE, 1.6, 5.5))
    elems.append(f'  <text class="small" x="{(x_sh+x_cl)/2:.1f}" y="{r_mt+54}" text-anchor="middle" style="fill:{PURPLE};font-weight:600">MHO / HH Jets</text>')
    elems.append(f'  <text class="small" x="{(x_sh+x_cl)/2:.1f}" y="{r_mt+218}" text-anchor="middle" style="fill:{CRIMSON};font-weight:600">5–6× Class I</text>')
    elems.append(f'  <text class="small" x="{(x_sh+x_cl)/2:.1f}" y="{r_mt+230}" text-anchor="middle" style="fill:{CRIMSON};font-weight:600">Protostar Surge</text>')
    elems.append(f'  <text class="small" x="{(x_sh+x_cl)/2:.1f}" y="{r_mt+242}" text-anchor="middle" style="fill:#9a3412">(Carina RDI / C&amp;C)</text>')

    elems.append(f'  <circle cx="{x_cl+50}" cy="{r_mt+144}" r="3.2" fill="{SLATE}"/>')
    elems.append(f'  <text class="small" x="{(x_cl+r_ml+r_pw)/2:.1f}" y="{r_mt+118}" text-anchor="middle" style="fill:#334155">Low YSO density</text>')
    elems.append(f'  <text class="small" x="{(x_cl+r_ml+r_pw)/2:.1f}" y="{r_mt+130}" text-anchor="middle" style="fill:#334155">(0.87 pc⁻²)</text>')
    elems.append(f'  <text class="small" x="{(x_cl+r_ml+r_pw)/2:.1f}" y="{r_mt+216}" text-anchor="middle" style="fill:#475569;font-weight:600">{tsub("A", "V", " ≈ 9–28 mag")}</text>')

    # Crisp white rounded pill banner across bottom for the 4-stage age sequence
    elems.append(
        f'  <rect x="{r_ml+8}" y="{r_mt+r_ph-34}" width="{r_pw-16}" height="28" rx="4" '
        'fill="#ffffff" fill-opacity="0.93" stroke="#cbd5e1" stroke-width="0.8"/>'
    )
    elems.append(arrow_line(r_ml + 18, r_mt + r_ph - 12, r_ml + r_pw - 18, r_mt + r_ph - 12, AXIS, 1.5, 6.0))
    elems.append(
        f'  <text class="small" x="{r_ml+r_pw/2:.1f}" y="{r_mt+r_ph-20}" text-anchor="middle" '
        'style="fill:#111827;font-weight:600">Chandra (−1.6 pc) → Gaia (−0.7) → Class II (0.0) → Class I (+0.45 pc)</text>'
    )

    elems.append(f'  <rect class="axis" x="{r_ml}" y="{r_mt}" width="{r_pw}" height="{r_ph}"/>')
    elems.append(f'  <text class="label" x="{r_ml+r_pw/2:.1f}" y="{H-20}" text-anchor="middle">Signed Distance Across Ionization Front {tsub("d", "front", " (pc)")}</text>')

    out = FIG_DIR / "tutorial04_yso_seds_qindex_and_hii_feedback.svg"
    out.write_text(svg_wrap(W, H, "YSO spectral classes I-III and expanding H II cavity radiative feedback", "\n".join(elems)), encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# Figure 5: Electron Degeneracy H-Burning Limit & Honaker+2026 Roman Substellar Track
# ---------------------------------------------------------------------------

def plot_tutorial05():
    W, H = 860, 420
    elems = [
        f'  <text class="title" x="{W/2:.1f}" y="25" text-anchor="middle">'
        "Substellar Electron Degeneracy Limit and Honaker et al. (2026) Roman Color Tracks</text>"
    ]

    # --- LEFT PANEL ---
    l_ml, l_mt, l_pw, l_ph = 66, 56, 355, 294
    r_left, r_right = math.log10(1.0), math.log10(0.05)
    t_lo, t_hi = 5.0, 7.0

    def lx(r_rsun):
        return l_ml + (math.log10(r_rsun) - r_left) / (r_right - r_left) * l_pw

    def ly(logT):
        return l_mt + l_ph - (logT - t_lo) / (t_hi - t_lo) * l_ph

    elems.append(
        f'  <text class="subtitle" x="{l_ml+l_pw/2:.1f}" y="46" text-anchor="middle">'
        f'Core Temperature {tsub("T", "c", "(R)")} During Contraction</text>'
    )

    for rv, lbl in ((1.0, "1.0"), (0.5, "0.5"), (0.2, "0.2"), (0.1, "0.1"), (0.05, "0.05")):
        x = lx(rv)
        elems.append(f'  <line class="grid" x1="{x:.1f}" y1="{l_mt}" x2="{x:.1f}" y2="{l_mt+l_ph}"/>')
        elems.append(f'  <text class="tick" x="{x:.1f}" y="{l_mt+l_ph+15}" text-anchor="middle">{lbl}</text>')
    sup_t = {5.0: "10⁵", 5.5: "3×10⁵", 6.0: "10⁶", 6.5: "3×10⁶", 7.0: "10⁷"}
    for tv in (5.0, 5.5, 6.0, 6.5, 7.0):
        y = ly(tv)
        elems.append(f'  <line class="grid" x1="{l_ml}" y1="{y:.1f}" x2="{l_ml+l_pw}" y2="{y:.1f}"/>')
        elems.append(f'  <text class="tick" x="{l_ml-8}" y="{y+3.5:.1f}" text-anchor="end">{sup_t[tv]}</text>')

    C1 = 1.00e7
    C2 = 2.6357e5

    y_h = ly(math.log10(3.0e6))
    y_d = ly(math.log10(0.8e6))
    elems.append(f'  <rect x="{l_ml}" y="{l_mt}" width="{l_pw}" height="{y_h-l_mt:.1f}" fill="#dbeafe" opacity="0.45"/>')
    elems.append(f'  <line x1="{l_ml}" y1="{y_h:.1f}" x2="{l_ml+l_pw}" y2="{y_h:.1f}" stroke="{BLUE}" stroke-width="1.5" stroke-dasharray="5,3"/>')
    elems.append(f'  <line x1="{l_ml}" y1="{y_d:.1f}" x2="{l_ml+l_pw}" y2="{y_d:.1f}" stroke="{AMBER}" stroke-width="1.3" stroke-dasharray="4,3"/>')

    masses = [
        (0.15, BLUE, "0.15 M☉ (M star)"),
        (0.075, GREEN, "0.075 M☉ (HBL, ~78 M_Jup)"),
        (0.040, AMBER, "0.040 M☉ (BD, ~42 M_Jup)"),
        (0.010, PURPLE, "0.010 M☉ (PMO, ~10 M_Jup)"),
    ]
    for m_msun, col, _ in masses:
        pts = []
        r_pk = (2.0 * C2 / C1) * (m_msun ** (-1.0 / 3.0))
        t_pk = (C1 * C1 / (4.0 * C2)) * (m_msun ** (4.0 / 3.0))
        for i in range(220):
            r = 10 ** (r_left + (r_right - r_left) * i / 219.0)
            tc = C1 * m_msun / r - C2 * (m_msun ** (2.0 / 3.0)) / (r * r)
            if tc > 10 ** t_lo:
                lt = math.log10(tc)
                if t_lo <= lt <= t_hi:
                    pts.append((lx(r), ly(lt)))
        elems.append(polyline(pts, col, 2.4))
        if m_msun <= 0.08 and 0.05 <= r_pk <= 1.0 and t_lo <= math.log10(t_pk) <= t_hi:
            elems.append(f'  <circle cx="{lx(r_pk):.1f}" cy="{ly(math.log10(t_pk)):.1f}" r="3.8" fill="{col}" stroke="#ffffff" stroke-width="1.1"/>')

    # Crisp pill labels for ignition thresholds placed on top of curves cleanly
    elems.append(pill_text(l_ml + 8, y_h - 6.0, "H-burning ignition (~3 × 10⁶ K)", BLUE, 152, anchor="start", h=12.5, fill="#eaf2ff"))
    elems.append(pill_text(l_ml + 8, y_d - 6.0, "D-burning ignition (~8 × 10⁵ K)", "#b45309", 152, anchor="start", h=12.5))

    elems.append(arrow_line(l_ml + 38, l_mt + l_ph - 16, l_ml + 168, l_mt + l_ph - 16, SLATE, 1.5, 6.0))
    elems.append(f'  <text class="small" x="{l_ml+103}" y="{l_mt+l_ph-22}" text-anchor="middle" style="fill:{SLATE};font-weight:600">Contraction → Degeneracy</text>')

    l_leg = [(col, "", lbl) for _, col, lbl in masses]
    elems.extend(legend_box(l_ml + l_pw - 168, l_mt + l_ph - 76, 162, l_leg, row_h=14.8))

    elems.append(f'  <rect class="axis" x="{l_ml}" y="{l_mt}" width="{l_pw}" height="{l_ph}"/>')
    elems.append(f'  <text class="label" x="{l_ml+l_pw/2:.1f}" y="{H-20}" text-anchor="middle">Radius R / R☉ (contracting left → right)</text>')
    elems.append(
        f'  <text class="label" x="19" y="{l_mt+l_ph/2:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 19 {l_mt+l_ph/2:.1f})">Central Temperature {tsub("T", "c", " (K)")}</text>'
    )

    # --- RIGHT PANEL: Zoomed Exact Honaker+2026 Roman Substellar Color-Color Track ---
    r_ml, r_mt, r_pw, r_ph = 496, 56, 342, 294
    cx_lo, cx_hi = -0.65, 0.90   # Zoomed cleanly onto the M0 -> L6 -> T8 loop!
    cy_lo, cy_hi = -0.05, 1.75

    def rx(c):
        return r_ml + (c - cx_lo) / (cx_hi - cx_lo) * r_pw

    def ry(c):
        return r_mt + r_ph - (c - cy_lo) / (cy_hi - cy_lo) * r_ph

    elems.append(
        f'  <text class="subtitle" x="{r_ml+r_pw/2:.1f}" y="46" text-anchor="middle">'
        "Honaker et al. (2026) Roman Substellar Locus</text>"
    )

    for xv in (-0.5, -0.25, 0.0, 0.25, 0.5, 0.75):
        x = rx(xv)
        elems.append(f'  <line class="grid" x1="{x:.1f}" y1="{r_mt}" x2="{x:.1f}" y2="{r_mt+r_ph}"/>')
        lbl = f"{xv:.2f}" if abs(xv * 4) % 2 == 1 else f"{xv:.1f}"
        elems.append(f'  <text class="tick" x="{x:.1f}" y="{r_mt+r_ph+15}" text-anchor="middle">{lbl}</text>')
    for yv in (0.0, 0.4, 0.8, 1.2, 1.6):
        y = ry(yv)
        elems.append(f'  <line class="grid" x1="{r_ml}" y1="{y:.1f}" x2="{r_ml+r_pw}" y2="{y:.1f}"/>')
        elems.append(f'  <text class="tick" x="{r_ml-8}" y="{y+3.5:.1f}" text-anchor="end">{yv:.1f}</text>')

    pts_field = []
    for i in range(180):
        sp = 28.5 * i / 179.0
        cx = eval_poly(HONAKER26[("F158-F213", "field")], sp)
        cy = eval_poly(HONAKER26[("F106-F158", "field")], sp)
        if cx_lo <= cx <= cx_hi and cy_lo <= cy <= cy_hi:
            pts_field.append((rx(cx), ry(cy)))
    elems.append(polyline(pts_field, BLUE, 2.3))

    pts_young = []
    for i in range(80):
        sp = 7.0 + 9.0 * i / 79.0
        cx = eval_poly(HONAKER26[("F158-F213", "young")], sp)
        cy = eval_poly(HONAKER26[("F106-F158", "young")], sp)
        if cx_lo <= cx <= cx_hi and cy_lo <= cy <= cy_hi:
            pts_young.append((rx(cx), ry(cy)))
    elems.append(polyline(pts_young, CORAL, 2.8))

    # Carefully spaced markers on Field track (zero overlap with loop or young track)
    field_marks = [
        (0, "M0", -16, 4),
        (7, "M7", 0, -10),
        (10, "L0", -16, -6),
        (16, "L6", -14, -8),
        (20, "T0", -16, 1),
        (24, "T4", -18, 2),
        (28, "T8", 16, 4),
    ]
    for sp, lbl, dx_l, dy_l in field_marks:
        cx = eval_poly(HONAKER26[("F158-F213", "field")], sp)
        cy = eval_poly(HONAKER26[("F106-F158", "field")], sp)
        elems.append(f'  <circle cx="{rx(cx):.1f}" cy="{ry(cy):.1f}" r="3.4" fill="{BLUE}" stroke="#ffffff" stroke-width="0.9"/>')
        if lbl in ("M7", "L0"):
            elems.append(pill_text(rx(cx) + dx_l, ry(cy) + dy_l, lbl, BLUE, 20, h=11.0))
        else:
            elems.append(f'  <text class="small" x="{rx(cx)+dx_l:.1f}" y="{ry(cy)+dy_l:.1f}" text-anchor="middle" style="fill:{BLUE};font-weight:600">{lbl}</text>')

    # Young L0-L6 PMO markers cleanly placed to the right of the coral track
    for sp, lbl, dx_l, dy_l in ((7, "yM7", 18, 8), (10, "yL0", 17, 6), (13, "yL3", 17, 5), (16, "yL6", 17, 3)):
        cx = eval_poly(HONAKER26[("F158-F213", "young")], sp)
        cy = eval_poly(HONAKER26[("F106-F158", "young")], sp)
        elems.append(f'  <circle cx="{rx(cx):.1f}" cy="{ry(cy):.1f}" r="3.8" fill="{CORAL}" stroke="#ffffff" stroke-width="1.0"/>')
        elems.append(f'  <text class="small" x="{rx(cx)+dx_l:.1f}" y="{ry(cy)+dy_l:.1f}" text-anchor="middle" style="fill:{CORAL};font-weight:600">{lbl}</text>')

    # Orion R_V=5.4 A_V=3 mag reddening arrow placed cleanly in open mid-left zone (zero overlap!)
    ax0, ay0 = -0.56, 0.56
    d_x = 3.0 * (gordon23_ax_over_av(1.577, 5.4) - gordon23_ax_over_av(2.125, 5.4))
    d_y = 3.0 * (gordon23_ax_over_av(1.060, 5.4) - gordon23_ax_over_av(1.577, 5.4))
    elems.append(arrow_line(rx(ax0), ry(ay0), rx(ax0 + d_x), ry(ay0 + d_y), GREEN, 2.3, 7.0))
    elems.append(f'  <text class="small" x="{rx(ax0+d_x*0.5)-12:.1f}" y="{ry(ay0+d_y*0.5)-4:.1f}" text-anchor="end" style="fill:{GREEN};font-weight:600">{tsub("A", "V", " = 3")}</text>')
    elems.append(f'  <text class="small" x="{rx(ax0+d_x*0.5)-12:.1f}" y="{ry(ay0+d_y*0.5)+8:.1f}" text-anchor="end" style="fill:{GREEN}">({tsub("R", "V", "=5.4")})</text>')

    # Clean atmospheric callouts in bottom-right empty space
    elems.append(f'  <text class="small" x="{rx(0.46):.1f}" y="{ry(0.22):.1f}" text-anchor="middle" style="fill:{SLATE};font-weight:600">2.2 μm CH₄ absorption</text>')
    elems.append(f'  <text class="small" x="{rx(0.46):.1f}" y="{ry(0.11):.1f}" text-anchor="middle" style="fill:{SLATE}">turns T dwarfs blueward</text>')

    r_leg = [
        (CORAL, "", "Young 1–2 Myr (M7–L6 PMOs)"),
        (BLUE, "", "Field dwarfs (M0–L8–T8)"),
        (GREEN, "", f'Orion reddening ({tsub("A", "V", " = 3")})'),
    ]
    elems.extend(legend_box(r_ml + 8, r_mt + 8, 178, r_leg, row_h=14.8))

    elems.append(f'  <rect class="axis" x="{r_ml}" y="{r_mt}" width="{r_pw}" height="{r_ph}"/>')
    elems.append(f'  <text class="label" x="{r_ml+r_pw/2:.1f}" y="{H-20}" text-anchor="middle">Roman Color F158 − F213 (AB mag)</text>')
    elems.append(
        f'  <text class="label" x="{r_ml-38}" y="{r_mt+r_ph/2:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 {r_ml-38} {r_mt+r_ph/2:.1f})">Roman Color F106 − F158 (AB mag)</text>'
    )

    out = FIG_DIR / "tutorial05_degeneracy_hbl_and_substellar_colors.svg"
    out.write_text(svg_wrap(W, H, "Electron degeneracy hydrogen-burning limit and Honaker 2026 Roman substellar colors", "\n".join(elems)), encoding="utf-8")
    return out


def main():
    outputs = [
        plot_tutorial01(),
        plot_tutorial02(),
        plot_tutorial03(),
        plot_tutorial04(),
        plot_tutorial05(),
    ]
    for path in outputs:
        ET.fromstring(path.read_text(encoding="utf-8"))
        print(f"Wrote & XML-validated {path.name} ({path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
