"""Pure-Python SVG path/shape vectorizer + procedural sketch & precision stress-test icon library."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from typing import Dict, List, Tuple
import numpy as np


_CMD_RE = re.compile(r"[MmLlHhVvCcSsQqTtAaZz]|[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?")


def _sample_cubic(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, n: int = 14) -> List[np.ndarray]:
    t = np.linspace(0.0, 1.0, n + 1)[1:]
    mt = 1.0 - t
    pts = (
        (mt ** 3)[:, None] * p0
        + 3.0 * (mt ** 2 * t)[:, None] * p1
        + 3.0 * (mt * t ** 2)[:, None] * p2
        + (t ** 3)[:, None] * p3
    )
    return [p for p in pts]


def _sample_quad(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, n: int = 12) -> List[np.ndarray]:
    t = np.linspace(0.0, 1.0, n + 1)[1:]
    mt = 1.0 - t
    pts = (mt ** 2)[:, None] * p0 + 2.0 * (mt * t)[:, None] * p1 + (t ** 2)[:, None] * p2
    return [p for p in pts]


def _sample_arc(
    p0: np.ndarray,
    rx: float,
    ry: float,
    phi_deg: float,
    large_arc: int,
    sweep: int,
    p1: np.ndarray,
    n: int = 16,
) -> List[np.ndarray]:
    """SVG endpoint-to-center elliptical arc parameterization."""
    if np.allclose(p0, p1) or rx == 0.0 or ry == 0.0:
        return [p1.copy()]
    rx, ry = abs(rx), abs(ry)
    phi = np.deg2rad(phi_deg)
    cp, sp = np.cos(phi), np.sin(phi)
    mid = 0.5 * (p0 - p1)
    x1p = cp * mid[0] + sp * mid[1]
    y1p = -sp * mid[0] + cp * mid[1]

    lam = (x1p ** 2) / (rx ** 2) + (y1p ** 2) / (ry ** 2)
    if lam > 1.0:
        s = np.sqrt(lam)
        rx *= s
        ry *= s

    num = max(0.0, rx ** 2 * ry ** 2 - rx ** 2 * y1p ** 2 - ry ** 2 * x1p ** 2)
    den = max(1e-12, rx ** 2 * y1p ** 2 + ry ** 2 * x1p ** 2)
    coef = np.sqrt(num / den) * (-1.0 if large_arc == sweep else 1.0)
    cxp = coef * (rx * y1p / ry)
    cyp = coef * (-ry * x1p / rx)

    avg = 0.5 * (p0 + p1)
    cx = cp * cxp - sp * cyp + avg[0]
    cy = sp * cxp + cp * cyp + avg[1]

    def _ang(u: np.ndarray, v: np.ndarray) -> float:
        dot = float(np.clip(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12), -1.0, 1.0))
        a = np.arccos(dot)
        return -a if (u[0] * v[1] - u[1] * v[0]) < 0 else a

    v1 = np.array([(x1p - cxp) / rx, (y1p - cyp) / ry])
    v2 = np.array([(-x1p - cxp) / rx, (-y1p - cyp) / ry])
    theta1 = _ang(np.array([1.0, 0.0]), v1)
    dtheta = _ang(v1, v2)
    if not sweep and dtheta > 0:
        dtheta -= 2.0 * np.pi
    elif sweep and dtheta < 0:
        dtheta += 2.0 * np.pi

    ts = np.linspace(theta1, theta1 + dtheta, n + 1)[1:]
    out = []
    for th in ts:
        x = cp * rx * np.cos(th) - sp * ry * np.sin(th) + cx
        y = sp * rx * np.cos(th) + cp * ry * np.sin(th) + cy
        out.append(np.array([x, y], dtype=np.float64))
    return out


def parse_svg_path_d(d: str) -> List[np.ndarray]:
    """Parse an SVG path `d` attribute into a list of 2D polyline arrays (in SVG coordinates)."""
    tokens = _CMD_RE.findall(d)
    strokes: List[np.ndarray] = []
    cur_stroke: List[np.ndarray] = []
    cur = np.zeros(2, dtype=np.float64)
    start = np.zeros(2, dtype=np.float64)
    last_ctrl = np.zeros(2, dtype=np.float64)
    last_cmd = ""

    i = 0
    cmd = ""
    while i < len(tokens):
        tok = tokens[i]
        if tok.isalpha():
            cmd = tok
            i += 1
        elif not cmd:
            break

        def _f() -> float:
            nonlocal i
            val = float(tokens[i])
            i += 1
            return val

        if cmd in ("M", "m"):
            if cur_stroke:
                strokes.append(np.asarray(cur_stroke, dtype=np.float64))
                cur_stroke = []
            x, y = _f(), _f()
            cur = np.array([x, y]) if cmd == "M" else cur + np.array([x, y])
            start = cur.copy()
            cur_stroke.append(cur.copy())
            cmd = "L" if cmd == "M" else "l"
            last_cmd = "M"
        elif cmd in ("L", "l"):
            x, y = _f(), _f()
            cur = np.array([x, y]) if cmd == "L" else cur + np.array([x, y])
            cur_stroke.append(cur.copy())
            last_cmd = "L"
        elif cmd in ("H", "h"):
            x = _f()
            cur = np.array([x, cur[1]]) if cmd == "H" else np.array([cur[0] + x, cur[1]])
            cur_stroke.append(cur.copy())
            last_cmd = "H"
        elif cmd in ("V", "v"):
            y = _f()
            cur = np.array([cur[0], y]) if cmd == "V" else np.array([cur[0], cur[1] + y])
            cur_stroke.append(cur.copy())
            last_cmd = "V"
        elif cmd in ("C", "c"):
            x1, y1, x2, y2, x, y = _f(), _f(), _f(), _f(), _f(), _f()
            base = np.zeros(2) if cmd == "C" else cur
            p1, p2, p3 = base + [x1, y1], base + [x2, y2], base + [x, y]
            cur_stroke.extend(_sample_cubic(cur, p1, p2, p3))
            last_ctrl = p2
            cur = p3
            last_cmd = "C"
        elif cmd in ("S", "s"):
            x2, y2, x, y = _f(), _f(), _f(), _f()
            p1 = 2.0 * cur - last_ctrl if last_cmd in ("C", "S") else cur.copy()
            base = np.zeros(2) if cmd == "S" else cur
            p2, p3 = base + [x2, y2], base + [x, y]
            cur_stroke.extend(_sample_cubic(cur, p1, p2, p3))
            last_ctrl = p2
            cur = p3
            last_cmd = "S"
        elif cmd in ("Q", "q"):
            x1, y1, x, y = _f(), _f(), _f(), _f()
            base = np.zeros(2) if cmd == "Q" else cur
            p1, p2 = base + [x1, y1], base + [x, y]
            cur_stroke.extend(_sample_quad(cur, p1, p2))
            last_ctrl = p1
            cur = p2
            last_cmd = "Q"
        elif cmd in ("T", "t"):
            x, y = _f(), _f()
            p1 = 2.0 * cur - last_ctrl if last_cmd in ("Q", "T") else cur.copy()
            base = np.zeros(2) if cmd == "T" else cur
            p2 = base + [x, y]
            cur_stroke.extend(_sample_quad(cur, p1, p2))
            last_ctrl = p1
            cur = p2
            last_cmd = "T"
        elif cmd in ("A", "a"):
            rx, ry, rot, la, sw, x, y = _f(), _f(), _f(), int(_f()), int(_f()), _f(), _f()
            p1 = np.array([x, y]) if cmd == "A" else cur + np.array([x, y])
            cur_stroke.extend(_sample_arc(cur, rx, ry, rot, la, sw, p1))
            cur = p1
            last_cmd = "A"
        elif cmd in ("Z", "z"):
            if cur_stroke and not np.allclose(cur, start):
                cur_stroke.append(start.copy())
            cur = start.copy()
            if cur_stroke:
                strokes.append(np.asarray(cur_stroke, dtype=np.float64))
                cur_stroke = []
            last_cmd = "Z"
            cmd = ""
        else:
            break

    if len(cur_stroke) >= 2:
        strokes.append(np.asarray(cur_stroke, dtype=np.float64))
    return strokes


def parse_svg_xml(svg_str: str) -> List[np.ndarray]:
    """Parse full SVG XML (<path>, <rect>, <circle>, <ellipse>, <line>, <polyline>, <polygon>).

    Flips SVG Y-down into canvas Y-up coordinates automatically.
    """
    root = ET.fromstring(svg_str)
    strokes: List[np.ndarray] = []

    for elem in root.iter():
        tag = elem.tag.split("}")[-1].lower()
        if tag == "path" and "d" in elem.attrib:
            strokes.extend(parse_svg_path_d(elem.attrib["d"]))
        elif tag == "line":
            x1, y1 = float(elem.attrib.get("x1", 0)), float(elem.attrib.get("y1", 0))
            x2, y2 = float(elem.attrib.get("x2", 0)), float(elem.attrib.get("y2", 0))
            strokes.append(np.array([[x1, y1], [x2, y2]], dtype=np.float64))
        elif tag == "rect":
            x, y = float(elem.attrib.get("x", 0)), float(elem.attrib.get("y", 0))
            w, h = float(elem.attrib.get("width", 0)), float(elem.attrib.get("height", 0))
            strokes.append(np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h], [x, y]], dtype=np.float64))
        elif tag == "circle":
            cx, cy = float(elem.attrib.get("cx", 0)), float(elem.attrib.get("cy", 0))
            r = float(elem.attrib.get("r", 1))
            ang = np.linspace(0.0, 2.0 * np.pi, 28)
            strokes.append(np.column_stack([cx + r * np.cos(ang), cy + r * np.sin(ang)]))
        elif tag == "ellipse":
            cx, cy = float(elem.attrib.get("cx", 0)), float(elem.attrib.get("cy", 0))
            rx, ry = float(elem.attrib.get("rx", 1)), float(elem.attrib.get("ry", 1))
            ang = np.linspace(0.0, 2.0 * np.pi, 28)
            strokes.append(np.column_stack([cx + rx * np.cos(ang), cy + ry * np.sin(ang)]))
        elif tag in ("polyline", "polygon") and "points" in elem.attrib:
            nums = [float(v) for v in re.findall(r"[-+]?(?:\d*\.\d+|\d+)", elem.attrib["points"])]
            pts = np.asarray(nums, dtype=np.float64).reshape(-1, 2)
            if tag == "polygon" and len(pts) >= 2:
                pts = np.vstack([pts, pts[0:1]])
            if len(pts) >= 2:
                strokes.append(pts)

    # Flip Y-down -> Y-up
    flipped = []
    for s in strokes:
        p = s.copy()
        p[:, 1] = -p[:, 1]
        flipped.append(p)
    return flipped


def fit_strokes_to_box(
    strokes: List[np.ndarray],
    u0: float,
    v0: float,
    u1: float,
    v1: float,
    keep_aspect: bool = True,
) -> List[np.ndarray]:
    """Scale and center an arbitrary stroke set cleanly into target box [u0, u1] x [v0, v1]."""
    valid = [s for s in strokes if len(s) >= 2]
    if not valid:
        return []
    all_pts = np.vstack(valid)
    mn = np.min(all_pts, axis=0)
    mx = np.max(all_pts, axis=0)
    span = np.maximum(mx - mn, 1e-6)
    tgt_w = max(u1 - u0, 1e-4)
    tgt_h = max(v1 - v0, 1e-4)

    if keep_aspect:
        scale = min(tgt_w / span[0], tgt_h / span[1])
        sx, sy = scale, scale
    else:
        sx, sy = tgt_w / span[0], tgt_h / span[1]

    cx_src, cy_src = 0.5 * (mn[0] + mx[0]), 0.5 * (mn[1] + mx[1])
    cx_tgt, cy_tgt = 0.5 * (u0 + u1), 0.5 * (v0 + v1)

    out = []
    for s in valid:
        p = np.empty_like(s, dtype=np.float64)
        p[:, 0] = (s[:, 0] - cx_src) * sx + cx_tgt
        p[:, 1] = (s[:, 1] - cy_src) * sy + cy_tgt
        out.append(p)
    return out


# Built-in SVG icon & sketch library (ready for LLM <Sketch> or RL precision training!)
BUILTIN_SVGS: Dict[str, str] = {
    "robot": """
    <svg viewBox="0 0 100 100">
      <line x1="50" y1="8" x2="50" y2="22"/>
      <circle cx="50" cy="6" r="4"/>
      <rect x="20" y="22" width="60" height="50"/>
      <circle cx="37" cy="44" r="6"/>
      <circle cx="63" cy="44" r="6"/>
      <path d="M 34 60 Q 50 70 66 60"/>
      <line x1="12" y1="40" x2="20" y2="40"/>
      <line x1="80" y1="40" x2="88" y2="40"/>
      <rect x="30" y="74" width="40" height="18"/>
    </svg>
    """,
    "sun": """
    <svg viewBox="0 0 100 100">
      <circle cx="50" cy="50" r="22"/>
      <line x1="50" y1="10" x2="50" y2="22"/>
      <line x1="50" y1="78" x2="50" y2="90"/>
      <line x1="10" y1="50" x2="22" y2="50"/>
      <line x1="78" y1="50" x2="90" y2="50"/>
      <line x1="22" y1="22" x2="31" y2="31"/>
      <line x1="69" y1="69" x2="78" y2="78"/>
      <line x1="78" y1="22" x2="69" y2="31"/>
      <line x1="31" y1="69" x2="22" y2="78"/>
    </svg>
    """,
    "cloud_bolt": """
    <svg viewBox="0 0 100 100">
      <path d="M 24 58 C 12 58 10 40 24 38 C 28 20 56 18 62 34 C 78 32 86 46 76 58 Z"/>
      <polyline points="52,58 40,74 52,74 44,92"/>
    </svg>
    """,
    "house": """
    <svg viewBox="0 0 100 100">
      <polyline points="12,48 50,14 88,48"/>
      <rect x="20" y="48" width="60" height="40"/>
      <rect x="42" y="62" width="16" height="26"/>
      <rect x="26" y="56" width="12" height="12"/>
      <rect x="62" y="56" width="12" height="12"/>
    </svg>
    """,
    "rocket": """
    <svg viewBox="0 0 100 100">
      <path d="M 50 10 C 66 26 68 50 64 72 L 36 72 C 32 50 34 26 50 10 Z"/>
      <circle cx="50" cy="40" r="8"/>
      <polyline points="36,58 20,76 36,72"/>
      <polyline points="64,58 80,76 64,72"/>
      <polyline points="42,74 50,92 58,74"/>
    </svg>
    """,
    "coffee": """
    <svg viewBox="0 0 100 100">
      <rect x="20" y="38" width="46" height="44"/>
      <path d="M 66 46 C 84 46 84 72 66 72"/>
      <line x1="14" y1="86" x2="76" y2="86"/>
      <path d="M 32 30 Q 28 20 34 12"/>
      <path d="M 46 30 Q 42 20 48 12"/>
      <path d="M 58 30 Q 54 20 60 12"/>
    </svg>
    """,
    "star": """
    <svg viewBox="0 0 100 100">
      <polygon points="50,8 61,36 92,38 68,57 76,88 50,70 24,88 32,57 8,38 39,36"/>
    </svg>
    """,
    "heart": """
    <svg viewBox="0 0 100 100">
      <path d="M 50 84 C 22 64 12 44 16 28 C 20 14 38 12 50 28 C 62 12 80 14 84 28 C 88 44 78 64 50 84 Z"/>
    </svg>
    """,
    "cat": """
    <svg viewBox="0 0 100 100">
      <polyline points="22,42 18,14 40,28 60,28 82,14 78,42"/>
      <path d="M 22 42 C 18 72 34 86 50 86 C 66 86 82 72 78 42"/>
      <circle cx="38" cy="52" r="4"/>
      <circle cx="62" cy="52" r="4"/>
      <polygon points="46,62 54,62 50,67"/>
      <line x1="12" y1="58" x2="32" y2="60"/>
      <line x1="12" y1="68" x2="32" y2="66"/>
      <line x1="88" y1="58" x2="68" y2="60"/>
      <line x1="88" y1="68" x2="68" y2="66"/>
    </svg>
    """,
    "lightbulb": """
    <svg viewBox="0 0 100 100">
      <path d="M 36 66 C 22 54 24 24 50 20 C 76 24 78 54 64 66"/>
      <rect x="38" y="66" width="24" height="12"/>
      <line x1="40" y1="84" x2="60" y2="84"/>
      <line x1="50" y1="6" x2="50" y2="14"/>
      <line x1="18" y1="22" x2="26" y2="28"/>
      <line x1="82" y1="22" x2="74" y2="28"/>
    </svg>
    """,
    "space_scene": """
    <svg viewBox="0 0 140 100">
      <path d="M 48 14 C 60 28 62 48 58 66 L 38 66 C 34 48 36 28 48 14 Z"/>
      <circle cx="48" cy="40" r="6"/>
      <polyline points="38,54 25,70 38,66"/>
      <polyline points="58,54 71,70 58,66"/>
      <polyline points="42,68 48,84 54,68"/>
      <circle cx="106" cy="34" r="14"/>
      <path d="M 84 40 Q 106 28 128 28"/>
      <path d="M 86 42 Q 106 46 126 30"/>
      <polygon points="18,18 21,25 28,26 22,30 24,37 18,33 12,37 14,30 8,26 15,25"/>
      <line x1="108" y1="68" x2="108" y2="80"/>
      <line x1="102" y1="74" x2="114" y2="74"/>
    </svg>
    """,
}


def generate_geometric_stress_strokes(
    kind: str,
    rng: np.random.Generator,
) -> List[np.ndarray]:
    """Generate geometric precision benchmarks stressing curvature, sharp corners, and pen lifts."""
    if kind == "spiral":
        t = np.linspace(0.4, 5.2 * np.pi, 90)
        r = t / (5.5 * np.pi)
        return [np.column_stack([r * np.cos(t), r * np.sin(t)])]
    if kind == "lissajous":
        a, b = int(rng.integers(2, 5)), int(rng.integers(2, 5))
        t = np.linspace(0.0, 2.0 * np.pi, 110)
        return [np.column_stack([np.sin(a * t + 0.4), np.sin(b * t)])]
    if kind == "zigzag_grid":
        strokes = []
        for row in range(3):
            xs = np.linspace(-1.0, 1.0, 9)
            ys = np.array([0.18 if i % 2 == 0 else -0.18 for i in range(9)]) + (row - 1) * 0.55
            strokes.append(np.column_stack([xs, ys]))
        return strokes
    if kind == "concentric":
        strokes = []
        ang = np.linspace(0.0, 2.0 * np.pi, 32)
        for rad in (0.3, 0.62, 0.95):
            strokes.append(np.column_stack([rad * np.cos(ang), rad * np.sin(ang)]))
        # Crosshair ticks
        strokes.append(np.array([[-1.0, 0.0], [1.0, 0.0]]))
        strokes.append(np.array([[0.0, -1.0], [0.0, 1.0]]))
        return strokes
    # Default: sine wave + axes
    xs = np.linspace(-1.0, 1.0, 60)
    freq = float(rng.uniform(1.5, 3.0))
    return [
        np.array([[-1.0, 0.0], [1.0, 0.0]]),
        np.array([[-1.0, -0.8], [-1.0, 0.8]]),
        np.column_stack([xs, 0.65 * np.sin(freq * np.pi * xs)]),
    ]
