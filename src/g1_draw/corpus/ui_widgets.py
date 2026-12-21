"""OpenUI physical widget compiler, HitBox DOM registry, stroke planner, and RL corpus sampler."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Sequence, Tuple
import numpy as np

from .fonts import FONT_STYLES, FontStyle, text_to_strokes
from .svg_parser import BUILTIN_SVGS, fit_strokes_to_box, generate_geometric_stress_strokes, parse_svg_xml


@dataclass
class HitBox:
    """Interactive region on the physical whiteboard/paper bound to an OpenUI action."""

    widget_id: str
    kind: Literal["button", "checkbox", "draw_input"]
    label: str
    action_prompt: str
    # Board-local meters [u0, v0, u1, v1]
    u0: float
    v0: float
    u1: float
    v1: float


@dataclass
class DrawingTask:
    """Complete drawing task: ordered 2D board-meter strokes + interactive Physical DOM hitboxes."""

    name: str
    category: str  # "font", "ui_card", "ui_chart", "ui_flowchart", "ui_table", "svg", "geometric"
    strokes_uv_m: List[np.ndarray]
    hitboxes: List[HitBox] = field(default_factory=list)
    meta: Dict[str, str] = field(default_factory=dict)


@dataclass
class TimedWaypoint:
    """One dense reference waypoint in board-local meters for hybrid IK + RL tracking."""

    u_m: float
    v_m: float
    z_n: float  # target normal offset (0.0 = surface plane, >0 = retracted pen-up)
    pen_down: bool
    curvature: float  # local stroke curvature (1/m) for speed/corner conditioning
    tangent_u: float
    tangent_v: float
    stroke_idx: int


def _rounded_rect(u0: float, v0: float, u1: float, v1: float, r: float = 0.008) -> np.ndarray:
    r = min(r, 0.25 * (u1 - u0), 0.25 * (v1 - v0))
    # Start cleanly at bottom-left tangent (u0+r, v0) so straight bottom edge has zero mid-span seam step!
    pts: List[Tuple[float, float]] = [(float(u0 + r), float(v0))]
    corners = [
        (u1 - r, v0 + r, 270.0, 360.0),
        (u1 - r, v1 - r, 0.0, 90.0),
        (u0 + r, v1 - r, 90.0, 180.0),
        (u0 + r, v0 + r, 180.0, 270.0),
    ]
    for cx, cy, a0, a1 in corners:
        ang = np.linspace(np.deg2rad(a0), np.deg2rad(a1), 7)
        for a in ang:
            pts.append((float(cx + r * np.cos(a)), float(cy + r * np.sin(a))))
    pts.append((float(u0 + r), float(v0)))
    return np.asarray(pts, dtype=np.float64)


def _arrow(p0: Tuple[float, float], p1: Tuple[float, float], head: float = 0.011) -> List[np.ndarray]:
    a = np.asarray(p0, dtype=np.float64)
    b = np.asarray(p1, dtype=np.float64)
    d = b - a
    n = np.linalg.norm(d)
    if n < 1e-5:
        return []
    u = d / n
    perp = np.array([-u[1], u[0]])
    h = min(head, 0.45 * n)
    left = b - h * u + 0.58 * h * perp
    right = b - h * u - 0.58 * h * perp
    return [np.vstack([a, b]), np.vstack([left, b, right])]


def build_fine_arrows_and_text_task(
    canvas_w: float,
    canvas_h: float,
    font_style: FontStyle = "sans",
    margin_frac: float = 0.09,
) -> DrawingTask:
    """High-precision benchmark & curriculum task: crisp small text (15-20mm) + boxes + 4-way directional arrows."""
    w_eff = canvas_w * (1.0 - 2.0 * margin_frac)
    h_eff = canvas_h * (1.0 - 2.0 * margin_frac)
    u0, u1 = -0.5 * w_eff, 0.5 * w_eff
    v0, v1 = -0.5 * h_eff, 0.5 * h_eff

    strokes: List[np.ndarray] = []
    # Row 1: crisp medium-small title (~20 mm)
    h1 = min(0.020, 0.125 * h_eff, (0.90 * w_eff) / (9 * 0.90))
    s1, _ = text_to_strokes("G1 SMART", u0 + 0.04 * w_eff, v1 - 1.15 * h1, h1, style=font_style)
    strokes.extend(s1)

    # Row 2: fine small text (~15 mm) with crisp symbols & arrows
    h2 = min(0.0155, 0.095 * h_eff, (0.90 * w_eff) / (11 * 0.90))
    s2, _ = text_to_strokes("GO: A->B->C!", u0 + 0.04 * w_eff, v1 - 1.15 * h1 - 1.75 * h2, h2, style=font_style)
    strokes.extend(s2)

    # Row 3: 3 crisp diagram boxes connected by clean directional arrows
    bw = 0.22 * w_eff
    bh = min(0.26 * h_eff, 0.048)
    gap = 0.14 * w_eff
    cy = v0 + 0.40 * h_eff
    x_starts = [u0 + 0.03 * w_eff + i * (bw + gap) for i in range(3)]
    labels = ("ASK", "UI", "G1")
    for i, (bx, lbl) in enumerate(zip(x_starts, labels)):
        strokes.append(_rounded_rect(bx, cy - 0.5 * bh, bx + bw, cy + 0.5 * bh, r=0.005))
        lh = min(0.46 * bh, (0.76 * bw) / max(len(lbl) * 0.92, 2.0))
        lw = len(lbl) * lh * 0.72 * 1.24 - lh * 0.72 * 0.24
        ls, _ = text_to_strokes(lbl, bx + max(0.08 * bw, 0.5 * (bw - lw)), cy - 0.5 * lh, lh, style=font_style)
        strokes.extend(ls)
        if i < 2:
            strokes.extend(_arrow((bx + bw + 0.005, cy), (bx + bw + gap - 0.005, cy), head=min(0.010, 0.34 * gap)))

    # Vertical feedback arrows below boxes (testing crisp up/down/left arrowheads!)
    b0_cx = x_starts[0] + 0.5 * bw
    b1_cx = x_starts[1] + 0.5 * bw
    b2_cx = x_starts[2] + 0.5 * bw
    y_bot = v0 + 0.05 * h_eff
    strokes.extend(_arrow((b2_cx, cy - 0.5 * bh - 0.006), (b2_cx, y_bot), head=0.009))
    strokes.extend(_arrow((b2_cx - 0.008, y_bot), (b0_cx + 0.008, y_bot), head=0.010))
    strokes.extend(_arrow((b0_cx, y_bot + 0.004), (b0_cx, cy - 0.5 * bh - 0.006), head=0.009))
    strokes.extend(_arrow((b1_cx, y_bot + 0.005), (b1_cx, cy - 0.5 * bh - 0.006), head=0.009))

    return DrawingTask(name="fine_arrows_text", category="fine_arrows", strokes_uv_m=strokes, meta={"font_style": font_style})


def _checkbox(u_left: float, v_bot: float, size: float) -> np.ndarray:
    return np.array(
        [
            [u_left, v_bot],
            [u_left + size, v_bot],
            [u_left + size, v_bot + size],
            [u_left, v_bot + size],
            [u_left, v_bot],
        ],
        dtype=np.float64,
    )


def build_openui_card_task(
    canvas_w: float,
    canvas_h: float,
    title: str = "BURN THE CHAT",
    subtitle: str = "CHOOSE ACTION:",
    buttons: Sequence[Tuple[str, str]] = (("CHART", "Show benchmark bar chart"), ("SKETCH", "Draw a robot sketch")),
    sketch_name: Optional[str] = "robot",
    font_style: FontStyle = "sans",
    margin_frac: float = 0.10,
) -> DrawingTask:
    """Compile an interactive OpenUI Card (header + optional SVG sketch + physical checkbox buttons)."""
    w_eff = canvas_w * (1.0 - 2.0 * margin_frac)
    h_eff = canvas_h * (1.0 - 2.0 * margin_frac)
    u0, u1 = -0.5 * w_eff, 0.5 * w_eff
    v0, v1 = -0.5 * h_eff, 0.5 * h_eff

    strokes: List[np.ndarray] = []
    hitboxes: List[HitBox] = []

    # Outer rounded card border + header divider
    strokes.append(_rounded_rect(u0, v0, u1, v1, r=min(0.012, 0.05 * min(w_eff, h_eff))))
    header_y = v1 - 0.24 * h_eff
    strokes.append(np.array([[u0 + 0.002, header_y], [u1 - 0.002, header_y]], dtype=np.float64))

    # Header title (generous crisp legible cap height)
    title_h = min(0.15 * h_eff, (0.86 * w_eff) / max(len(title) * 0.90, 4.0))
    t_strokes, _ = text_to_strokes(title, u0 + 0.06 * w_eff, header_y + 0.045 * h_eff, title_h, style=font_style)
    strokes.extend(t_strokes)

    # Split body: left column = subtitle + interactive buttons; right column = SVG sketch (if any)
    body_right_text = u0 + (0.55 * w_eff if sketch_name else 0.94 * w_eff)
    sub_h = min(0.105 * h_eff, (body_right_text - u0 - 0.06 * w_eff) / max(len(subtitle) * 1.08, 4.5))
    sub_y = header_y - 0.19 * h_eff
    st, _ = text_to_strokes(subtitle, u0 + 0.05 * w_eff, sub_y, sub_h, style=font_style)
    strokes.extend(st)

    # Interactive physical checkboxes / buttons (large enough for crisp marker rendering!)
    n_btn = max(1, len(buttons))
    btn_band_top = sub_y - 0.08 * h_eff
    btn_band_bot = v0 + 0.09 * h_eff
    row_h = (btn_band_top - btn_band_bot) / n_btn
    cb_size = min(0.62 * row_h, 0.145 * h_eff)

    for idx, (label, action) in enumerate(buttons):
        rv = btn_band_top - (idx + 0.80) * row_h
        cu = u0 + 0.05 * w_eff
        strokes.append(_checkbox(cu, rv, cb_size))
        hitboxes.append(
            HitBox(
                widget_id=f"btn_{idx}",
                kind="button",
                label=label,
                action_prompt=action,
                u0=cu,
                v0=rv,
                u1=cu + cb_size,
                v1=rv + cb_size,
            )
        )
        lbl_h = min(cb_size * 0.88, (body_right_text - (cu + cb_size + 0.03 * w_eff)) / max(len(label) * 1.00, 3.0))
        ls, _ = text_to_strokes(label, cu + cb_size + 0.03 * w_eff, rv + 0.06 * cb_size, lbl_h, style=font_style)
        strokes.extend(ls)

    # Right column SVG sketch
    if sketch_name and sketch_name in BUILTIN_SVGS:
        raw_svg = parse_svg_xml(BUILTIN_SVGS[sketch_name])
        sk_u0 = u0 + 0.58 * w_eff
        sk_u1 = u1 - 0.05 * w_eff
        sk_v0 = v0 + 0.07 * h_eff
        sk_v1 = header_y - 0.06 * h_eff
        strokes.extend(fit_strokes_to_box(raw_svg, sk_u0, sk_v0, sk_u1, sk_v1, keep_aspect=True))

    return DrawingTask(
        name=f"openui_card_{sketch_name or 'text'}",
        category="ui_card",
        strokes_uv_m=strokes,
        hitboxes=hitboxes,
        meta={"font_style": font_style},
    )


def build_openui_barchart_task(
    canvas_w: float,
    canvas_h: float,
    title: str = "METRICS",
    labels: Sequence[str] = ("A", "B", "C", "D"),
    values: Sequence[float] = (0.45, 0.85, 0.65, 0.95),
    font_style: FontStyle = "sans",
    margin_frac: float = 0.11,
) -> DrawingTask:
    """Compile an OpenUI BarChart widget into exact physical strokes + a BACK/NEXT button."""
    w_eff = canvas_w * (1.0 - 2.0 * margin_frac)
    h_eff = canvas_h * (1.0 - 2.0 * margin_frac)
    u0, u1 = -0.5 * w_eff, 0.5 * w_eff
    v0, v1 = -0.5 * h_eff, 0.5 * h_eff

    strokes: List[np.ndarray] = []
    # Title
    th = min(0.11 * h_eff, (0.85 * w_eff) / max(len(title) * 0.95, 4.0))
    ts, _ = text_to_strokes(title, u0 + 0.04 * w_eff, v1 - th, th, style=font_style)
    strokes.extend(ts)

    # Axes
    ax_u0 = u0 + 0.10 * w_eff
    ax_u1 = u1 - 0.06 * w_eff
    ax_v0 = v0 + 0.18 * h_eff
    ax_v1 = v1 - 0.22 * h_eff
    strokes.append(np.array([[ax_u0, ax_v1], [ax_u0, ax_v0], [ax_u1, ax_v0]], dtype=np.float64))

    # Bars
    n = max(1, len(values))
    vmax = max(max(values), 1e-3)
    slot = (ax_u1 - ax_u0) / n
    bar_w = 0.58 * slot
    for i, (lbl, val) in enumerate(zip(labels, values)):
        bu0 = ax_u0 + i * slot + 0.21 * slot
        bu1 = bu0 + bar_w
        bh = (val / vmax) * (ax_v1 - ax_v0) * 0.92
        strokes.append(
            np.array([[bu0, ax_v0], [bu0, ax_v0 + bh], [bu1, ax_v0 + bh], [bu1, ax_v0]], dtype=np.float64)
        )
        lh = min(0.09 * h_eff, bar_w * 0.95)
        ls, _ = text_to_strokes(lbl[:3], bu0 + 0.1 * bar_w, v0 + 0.03 * h_eff, lh, style=font_style)
        strokes.extend(ls)

    return DrawingTask(name="openui_barchart", category="ui_chart", strokes_uv_m=strokes, meta={"font_style": font_style})


def build_openui_flowchart_task(
    canvas_w: float,
    canvas_h: float,
    nodes: Sequence[str] = ("LLM", "OPENUI", "G1"),
    font_style: FontStyle = "sans",
    margin_frac: float = 0.10,
) -> DrawingTask:
    """Compile a horizontal OpenUI Flowchart (boxes + directional arrows + labels)."""
    w_eff = canvas_w * (1.0 - 2.0 * margin_frac)
    h_eff = canvas_h * (1.0 - 2.0 * margin_frac)
    u0 = -0.5 * w_eff
    n = max(2, len(nodes))
    gap = 0.085 * w_eff
    box_w = (w_eff - (n - 1) * gap) / n
    box_h = min(0.46 * h_eff, box_w * 0.80)
    bv0, bv1 = -0.5 * box_h, 0.5 * box_h

    strokes: List[np.ndarray] = []
    for i, label in enumerate(nodes):
        bu0 = u0 + i * (box_w + gap)
        bu1 = bu0 + box_w
        strokes.append(_rounded_rect(bu0, bv0, bu1, bv1, r=0.008))
        lh = min(0.42 * box_h, (0.80 * box_w) / max(len(label) * 0.98, 2.0))
        # Center label horizontally inside each box (matches default tracking=0.30)
        lbl_w = len(label) * lh * 0.72 * 1.30 - lh * 0.72 * 0.30
        ls, _ = text_to_strokes(label, bu0 + max(0.08 * box_w, 0.5 * (box_w - lbl_w)), -0.5 * lh, lh, style=font_style)
        strokes.extend(ls)
        if i + 1 < n:
            strokes.extend(_arrow((bu1 + 0.004, 0.0), (bu1 + gap - 0.004, 0.0), head=min(0.012, 0.35 * gap)))

    return DrawingTask(name="openui_flowchart", category="ui_flowchart", strokes_uv_m=strokes, meta={"font_style": font_style})


def build_openui_draw_input_task(
    canvas_w: float,
    canvas_h: float,
    prompt_text: str = "DRAW HERE:",
    font_style: FontStyle = "sans",
    margin_frac: float = 0.10,
) -> DrawingTask:
    """Compile an OpenUI DrawInput form box + physical [ ] GO button."""
    w_eff = canvas_w * (1.0 - 2.0 * margin_frac)
    h_eff = canvas_h * (1.0 - 2.0 * margin_frac)
    u0, u1 = -0.5 * w_eff, 0.5 * w_eff
    v0, v1 = -0.5 * h_eff, 0.5 * h_eff

    strokes: List[np.ndarray] = []
    th = min(0.11 * h_eff, (0.85 * w_eff) / max(len(prompt_text) * 0.95, 5.0))
    ts, _ = text_to_strokes(prompt_text, u0, v1 - th, th, style=font_style)
    strokes.extend(ts)

    # Big empty drawing box
    box_v1 = v1 - 0.22 * h_eff
    box_v0 = v0 + 0.22 * h_eff
    strokes.append(_rounded_rect(u0, box_v0, u1, box_v1, r=0.008))

    # [ ] GO submit checkbox at bottom right
    cb = min(0.14 * h_eff, 0.032)
    cu = u1 - cb - 0.18 * w_eff
    cv = v0 + 0.02 * h_eff
    strokes.append(_checkbox(cu, cv, cb))
    gs, _ = text_to_strokes("GO", cu + cb + 0.02 * w_eff, cv + 0.06 * cb, cb * 0.85, style=font_style)
    strokes.extend(gs)

    hitboxes = [
        HitBox("input_0", "draw_input", prompt_text, "submit_drawing", u0, box_v0, u1, box_v1),
        HitBox("btn_go", "button", "GO", "Submit drawn input box", cu, cv, cu + cb, cv + cb),
    ]
    return DrawingTask(name="openui_draw_input", category="ui_form", strokes_uv_m=strokes, hitboxes=hitboxes)


_SAMPLE_WORDS = [
    "HELLO WORLD", "OPENUI G1", "BURN CHAT", "AI STUDIO", "ROBOTICS",
    "STATUS: OK", "NEXT ->", "SCORE 98%", "REVO 2", "PLAN A/B",
    "2026-12-20", "TASK DONE!", "LIVE UI", "FAST + CLEAN", "SIM 2 REAL",
]


def sample_corpus_task(
    canvas_w: float,
    canvas_h: float,
    rng: np.random.Generator,
    categories: Optional[Sequence[str]] = None,
) -> DrawingTask:
    """Sample a diverse drawing task heavily weighted toward crisp small text, arrows, OpenUI widgets & SVGs."""
    all_cats = categories if categories is not None else (
        "small_text", "small_text", "fine_arrows", "fine_arrows",
        "font", "ui_card", "ui_chart", "ui_flowchart", "ui_form", "svg", "geometric",
    )
    cat = all_cats[int(rng.integers(0, len(all_cats)))]
    style: FontStyle = FONT_STYLES[int(rng.integers(0, len(FONT_STYLES)))]

    if cat == "fine_arrows":
        if rng.random() < 0.55:
            return build_fine_arrows_and_text_task(canvas_w, canvas_h, font_style=style)
        # Randomized multi-directional arrow & mini-box network (teaches razor-sharp arrowheads at any angle!)
        strokes: List[np.ndarray] = []
        w_eff, h_eff = 0.78 * canvas_w, 0.74 * canvas_h
        n_arr = int(rng.integers(5, 9))
        for _ in range(n_arr):
            p0 = (float(rng.uniform(-0.42 * w_eff, 0.42 * w_eff)), float(rng.uniform(-0.40 * h_eff, 0.40 * h_eff)))
            ang = float(rng.uniform(0.0, 2.0 * np.pi))
            dist = float(rng.uniform(0.028, 0.085))
            p1 = (
                float(np.clip(p0[0] + dist * np.cos(ang), -0.45 * w_eff, 0.45 * w_eff)),
                float(np.clip(p0[1] + dist * np.sin(ang), -0.44 * h_eff, 0.44 * h_eff)),
            )
            strokes.extend(_arrow(p0, p1, head=float(rng.uniform(0.007, 0.013))))
        # Add 2 small labeled checkboxes
        for k in range(2):
            cu = float(rng.uniform(-0.40 * w_eff, 0.25 * w_eff))
            cv = float(rng.uniform(-0.36 * h_eff, 0.26 * h_eff))
            sz = float(rng.uniform(0.016, 0.026))
            strokes.append(_checkbox(cu, cv, sz))
            lbl = _SAMPLE_WORDS[int(rng.integers(0, len(_SAMPLE_WORDS)))][:4]
            ls, _ = text_to_strokes(lbl, cu + sz + 0.008, cv + 0.002, sz * 0.85, style=style, rng=rng)
            strokes.extend(ls)
        return DrawingTask(name=f"fine_arrows_{style}", category="fine_arrows", strokes_uv_m=strokes)

    if cat == "small_text":
        # Dense 2-3 lines of 13-22 mm small text (specifically trains ultra-legible small typography!)
        n_lines = int(rng.integers(2, 4))
        lines = [_SAMPLE_WORDS[int(rng.integers(0, len(_SAMPLE_WORDS)))] for _ in range(n_lines)]
        txt = "\n".join(lines)
        char_h = float(rng.uniform(0.013, 0.022))
        raw_strokes, (u0, v0, u1, v1) = text_to_strokes(txt, 0.0, 0.0, char_h, style=style, rng=rng)
        w_eff, h_eff = 0.82 * canvas_w, 0.78 * canvas_h
        bw, bh = max(u1 - u0, 1e-4), max(v1 - v0, 1e-4)
        scale = min(1.0, w_eff / bw, h_eff / bh)
        cu, cv = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
        fitted = []
        for s in raw_strokes:
            p = s.copy()
            p[:, 0] = (p[:, 0] - cu) * scale
            p[:, 1] = (p[:, 1] - cv) * scale
            fitted.append(p)
        return DrawingTask(name=f"small_text_{style}", category="small_text", strokes_uv_m=fitted, meta={"text": txt})

    if cat == "font":
        # Random 1- or 2-line string in a randomized font style & scale
        w1 = _SAMPLE_WORDS[int(rng.integers(0, len(_SAMPLE_WORDS)))]
        if rng.random() < 0.45:
            w2 = _SAMPLE_WORDS[int(rng.integers(0, len(_SAMPLE_WORDS)))]
            txt = f"{w1}\n{w2}"
        else:
            txt = w1 if rng.random() < 0.6 else w1.lower()
        raw_strokes, _ = text_to_strokes(txt, 0.0, 0.0, 0.05, style=style, rng=rng)
        margin = float(rng.uniform(0.12, 0.22))
        fitted = fit_strokes_to_box(
            raw_strokes,
            -0.5 * canvas_w * (1.0 - 2.0 * margin),
            -0.5 * canvas_h * (1.0 - 2.0 * margin),
            0.5 * canvas_w * (1.0 - 2.0 * margin),
            0.5 * canvas_h * (1.0 - 2.0 * margin),
            keep_aspect=True,
        )
        return DrawingTask(
            name=f"font_{style}",
            category="font",
            strokes_uv_m=fitted,
            meta={"text": txt, "font_style": style},
        )

    if cat == "ui_card":
        svg_keys = list(BUILTIN_SVGS.keys())
        sk = svg_keys[int(rng.integers(0, len(svg_keys)))] if rng.random() < 0.75 else None
        title = _SAMPLE_WORDS[int(rng.integers(0, len(_SAMPLE_WORDS)))]
        return build_openui_card_task(canvas_w, canvas_h, title=title, sketch_name=sk, font_style=style)

    if cat == "ui_chart":
        vals = [float(rng.uniform(0.2, 1.0)) for _ in range(int(rng.integers(3, 6)))]
        lbls = [f"T{i+1}" for i in range(len(vals))]
        return build_openui_barchart_task(canvas_w, canvas_h, labels=lbls, values=vals, font_style=style)

    if cat == "ui_flowchart":
        triplets = [("ASK", "UI", "G1"), ("PLAN", "DRAW", "ACT"), ("IN", "RL", "INK")]
        return build_openui_flowchart_task(canvas_w, canvas_h, nodes=triplets[int(rng.integers(0, len(triplets)))], font_style=style)

    if cat == "ui_form":
        return build_openui_draw_input_task(canvas_w, canvas_h, font_style=style)

    if cat == "svg":
        svg_keys = list(BUILTIN_SVGS.keys())
        sk = svg_keys[int(rng.integers(0, len(svg_keys)))]
        raw_strokes = parse_svg_xml(BUILTIN_SVGS[sk])
        margin = float(rng.uniform(0.12, 0.20))
        fitted = fit_strokes_to_box(
            raw_strokes,
            -0.5 * canvas_w * (1.0 - 2.0 * margin),
            -0.5 * canvas_h * (1.0 - 2.0 * margin),
            0.5 * canvas_w * (1.0 - 2.0 * margin),
            0.5 * canvas_h * (1.0 - 2.0 * margin),
            keep_aspect=True,
        )
        return DrawingTask(name=f"svg_{sk}", category="svg", strokes_uv_m=fitted, meta={"svg": sk})

    # Geometric stress test
    gkinds = ("spiral", "lissajous", "zigzag_grid", "concentric", "sine")
    gk = gkinds[int(rng.integers(0, len(gkinds)))]
    raw_strokes = generate_geometric_stress_strokes(gk, rng)
    fitted = fit_strokes_to_box(
        raw_strokes, -0.38 * canvas_w, -0.38 * canvas_h, 0.38 * canvas_w, 0.38 * canvas_h, keep_aspect=True
    )
    return DrawingTask(name=f"geom_{gk}", category="geometric", strokes_uv_m=fitted, meta={"geom": gk})


def optimize_stroke_order(strokes: Sequence[np.ndarray]) -> List[np.ndarray]:
    """Greedy nearest-neighbor ordering (with stroke reversal allowed) to minimize pen-up air travel."""
    remaining = [np.asarray(s, dtype=np.float64) for s in strokes if len(s) >= 2]
    if len(remaining) <= 1:
        return remaining
    ordered: List[np.ndarray] = []
    cur = np.array([-0.5, 0.5], dtype=np.float64)  # start near top-left
    while remaining:
        best_i = 0
        best_rev = False
        best_d = 1e18
        for i, s in enumerate(remaining):
            d_fwd = float(np.linalg.norm(s[0] - cur))
            d_rev = float(np.linalg.norm(s[-1] - cur))
            if d_fwd < best_d:
                best_d, best_i, best_rev = d_fwd, i, False
            if d_rev < best_d:
                best_d, best_i, best_rev = d_rev, i, True
        chosen = remaining.pop(best_i)
        if best_rev:
            chosen = chosen[::-1].copy()
        ordered.append(chosen)
        cur = chosen[-1]
    return ordered


def _resample_polyline(pts: np.ndarray, step_m: float = 0.0018, fine_step_m: float = 0.00095) -> np.ndarray:
    """Adaptive arc-length resampling: ultra-fine spacing on short features (small letters/arrows) & near sharp vertices."""
    if len(pts) < 2:
        return pts
    segs = np.diff(pts, axis=0)
    lens = np.linalg.norm(segs, axis=1)
    total_len = float(np.sum(lens))
    is_short_feature = total_len < 0.036

    # Identify sharp vertex indices (>= 32 deg turn) so entry/exit around corners gets fine spacing!
    sharp = np.zeros(len(pts), dtype=bool)
    for i in range(1, len(pts) - 1):
        if lens[i - 1] > 1e-6 and lens[i] > 1e-6:
            c = float(np.clip(np.dot(segs[i - 1], segs[i]) / (lens[i - 1] * lens[i]), -1.0, 1.0))
            if np.arccos(c) >= 0.55:
                sharp[i] = True

    out = [pts[0]]
    for i in range(len(pts) - 1):
        p0, p1 = pts[i], pts[i + 1]
        seg = p1 - p0
        length = float(lens[i])
        if length < 1e-6:
            continue
        loc_step = fine_step_m if (is_short_feature or sharp[i] or sharp[i + 1] or length < 0.010) else step_m
        n_steps = max(1, int(np.ceil(length / loc_step)))
        for k in range(1, n_steps + 1):
            out.append(p0 + (k / n_steps) * seg)
    return np.asarray(out, dtype=np.float64)


def plan_drawing_waypoints(
    strokes_uv_m: Sequence[np.ndarray],
    step_m: float = 0.0022,
    pen_up_z_m: float = 0.028,
    touch_down_steps: int = 4,
    lift_off_steps: int = 4,
    travel_step_m: float = 0.013,
    optimize_order: bool = True,
    corner_dwell_rad: float = 0.55,
) -> List[TimedWaypoint]:
    """Convert 2D board-meter strokes into crisp calligraphy 3D trajectory waypoints with sharp-corner settles."""
    ordered = optimize_stroke_order(strokes_uv_m) if optimize_order else list(strokes_uv_m)
    waypoints: List[TimedWaypoint] = []
    prev_uv: Optional[np.ndarray] = None

    for s_idx, raw_s in enumerate(ordered):
        s = _resample_polyline(raw_s, step_m=step_m, fine_step_m=min(0.00125, 0.65 * step_m))
        if len(s) < 2:
            continue

        # 1) Pen-up air travel from previous stroke end -> new stroke start
        start_uv = s[0]
        if prev_uv is not None:
            dist = float(np.linalg.norm(start_uv - prev_uv))
            n_tr = max(2, int(np.ceil(dist / travel_step_m)))
            for k in range(1, n_tr + 1):
                a = k / n_tr
                uv = (1.0 - a) * prev_uv + a * start_uv
                tu, tv = (start_uv - prev_uv) / max(dist, 1e-6)
                waypoints.append(TimedWaypoint(float(uv[0]), float(uv[1]), pen_up_z_m, False, 0.0, float(tu), float(tv), s_idx))
        else:
            waypoints.append(TimedWaypoint(float(start_uv[0]), float(start_uv[1]), pen_up_z_m, False, 0.0, 0.0, 0.0, s_idx))

        # 2) Controlled approach / touch-down onto board normal + crisp start anchor dwell
        for k in range(1, touch_down_steps + 1):
            z_k = pen_up_z_m * (1.0 - k / touch_down_steps)
            waypoints.append(
                TimedWaypoint(float(start_uv[0]), float(start_uv[1]), z_k, k == touch_down_steps, 0.0, 0.0, 0.0, s_idx)
            )
        waypoints.append(TimedWaypoint(float(start_uv[0]), float(start_uv[1]), 0.0, True, 0.0, 0.0, 0.0, s_idx))

        # 3) Active pen-down stroke with local tangent, curvature, and sharp/hairpin vertex dwells
        for j in range(len(s)):
            p = s[j]
            p_prev = s[max(0, j - 1)]
            p_next = s[min(len(s) - 1, j + 1)]
            v1 = p - p_prev
            v2 = p_next - p
            n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
            t_vec = v2 / n2 if n2 > 1e-6 else (v1 / n1 if n1 > 1e-6 else np.array([1.0, 0.0]))
            angle = 0.0
            if n1 > 1e-6 and n2 > 1e-6:
                u1, u2 = v1 / n1, v2 / n2
                cos_a = float(np.clip(np.dot(u1, u2), -1.0, 1.0))
                angle = float(np.arccos(cos_a))
                curv = angle / max(0.5 * (n1 + n2), 1e-4)
            else:
                curv = 0.0
            wp_j = TimedWaypoint(float(p[0]), float(p[1]), 0.0, True, curv, float(t_vec[0]), float(t_vec[1]), s_idx)
            waypoints.append(wp_j)
            if 0 < j < len(s) - 1 and angle >= corner_dwell_rad:
                waypoints.append(wp_j)  # sharp corner settle (letters/boxes)
                if angle >= 1.15:
                    waypoints.append(wp_j)  # extra hairpin settle (arrowheads, A/M/W/K/Z peaks!)

        # 4) Settle stroke endpoint + clean vertical lift-off along surface normal
        end_uv = s[-1]
        waypoints.append(TimedWaypoint(float(end_uv[0]), float(end_uv[1]), 0.0, True, 0.0, 0.0, 0.0, s_idx))
        for k in range(1, lift_off_steps + 1):
            z_k = pen_up_z_m * (k / lift_off_steps)
            waypoints.append(TimedWaypoint(float(end_uv[0]), float(end_uv[1]), z_k, False, 0.0, 0.0, 0.0, s_idx))
        prev_uv = end_uv

    return waypoints
