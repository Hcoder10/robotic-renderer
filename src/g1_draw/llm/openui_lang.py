"""Real OpenUI Lang (`thesysdev/openui`) parser & Physical Humanoid Whiteboard Renderer.

Parses genuine line-oriented OpenUI Lang programs:
    root = Card([header, choices])
    header = Header("GO?")
    choices = Row([c1, c2])
    c1 = Checkbox("Y", @ToAssistant("ROBOTIC RENDERER"))
    c2 = Checkbox("N", @ToAssistant("HI G1"))

Compiles parsed OpenUI Lang component trees directly into crisp, large-scale physical dry-erase
marker strokes and physical camera HitBoxes for the Unitree G1 "Robotic Renderer".
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from ..corpus.fonts import FontStyle, text_to_strokes
from ..corpus.svg_parser import fit_strokes_to_box
from ..corpus.ui_widgets import DrawingTask, HitBox, _checkbox


OPENUI_INTRO_PROGRAM = """root = Card([header, choices])
header = Header("GO?")
choices = Row([opt_yes, opt_no])
opt_yes = Checkbox("Y", @ToAssistant("ROBOTIC RENDERER"))
opt_no = Checkbox("N", @ToAssistant("HI G1"))"""

OPENUI_TITLE_PROGRAM = """root = Card([line1, line2])
line1 = Header("ROBOTIC")
line2 = Header("RENDERER")"""


@dataclass
class OpenUINode:
    kind: str
    args: List[Any] = field(default_factory=list)


@dataclass
class OpenUIAction:
    name: str
    payload: str


def _split_top_level(s: str, sep: str = ",") -> List[str]:
    parts: List[str] = []
    cur: List[str] = []
    depth = 0
    in_str = False
    esc = False
    for ch in s:
        if esc:
            cur.append(ch)
            esc = False
            continue
        if ch == "\\" and in_str:
            cur.append(ch)
            esc = True
            continue
        if ch == '"':
            in_str = not in_str
            cur.append(ch)
            continue
        if not in_str:
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth = max(0, depth - 1)
            elif ch == sep and depth == 0:
                parts.append("".join(cur).strip())
                cur = []
                continue
        cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)
    return parts


def _parse_expr(expr: str, env: Dict[str, Any]) -> Any:
    s = expr.strip()
    if not s:
        return None
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        return s[1:-1]
    if s == "true":
        return True
    if s == "false":
        return False
    if s == "null":
        return None
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        return [_parse_expr(p, env) for p in _split_top_level(inner)] if inner else []
    m_act = re.match(r"^@([A-Za-z_][A-Za-z0-9_]*)\((.*)\)$", s)
    if m_act:
        aname = m_act.group(1)
        aargs = [_parse_expr(p, env) for p in _split_top_level(m_act.group(2))]
        return OpenUIAction(name=aname, payload=str(aargs[0]) if aargs else "")
    m_call = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\((.*)\)$", s)
    if m_call:
        cname = m_call.group(1)
        cargs = [_parse_expr(p, env) for p in _split_top_level(m_call.group(2))]
        return OpenUINode(kind=cname, args=cargs)
    if re.match(r"^-?\d+(?:\.\d+)?$", s):
        return float(s) if "." in s else int(s)
    if s in env:
        return env[s]
    return s


def parse_openui_lang(program: str) -> OpenUINode:
    """Parse a line-oriented OpenUI Lang program (supports forward identifier references)."""
    raw_assigns: Dict[str, str] = {}
    order: List[str] = []
    for raw_line in program.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("//") or "=" not in line:
            continue
        ident, rhs = line.split("=", 1)
        ident = ident.strip()
        raw_assigns[ident] = rhs.strip()
        order.append(ident)

    # Resolve bottom-up (multiple passes handle forward refs like `root = Card([header, choices])`)
    env: Dict[str, Any] = {}
    for _ in range(len(order) + 2):
        for ident in reversed(order):
            env[ident] = _parse_expr(raw_assigns[ident], env)

    root = env.get("root") or (env[order[0]] if order else OpenUINode("Card", []))
    return root if isinstance(root, OpenUINode) else OpenUINode("Header", [str(root)])


def compile_openui_lang_to_task(
    program: str,
    board_w: float,
    board_h: float,
    style: FontStyle = "sans",
) -> DrawingTask:
    """Compile a real OpenUI Lang component tree into big, bold G1 whiteboard strokes + HitBoxes."""
    root = parse_openui_lang(program)
    children: List[OpenUINode] = []
    if root.kind in ("Card", "Column", "Stack") and root.args and isinstance(root.args[0], list):
        children = [c for c in root.args[0] if isinstance(c, OpenUINode)]
    else:
        children = [root]

    w_eff, h_eff = 0.88 * board_w, 0.86 * board_h
    u0, u1 = -0.5 * w_eff, 0.5 * w_eff
    v0, v1 = -0.5 * h_eff, 0.5 * h_eff
    strokes: List[np.ndarray] = []
    hitboxes: List[HitBox] = []

    n_rows = max(1, len(children))
    row_h = h_eff / n_rows

    for r_i, node in enumerate(children):
        ry1 = v1 - r_i * row_h - 0.04 * row_h
        ry0 = v1 - (r_i + 1) * row_h + 0.06 * row_h
        if node.kind in ("Header", "Text") and node.args:
            txt = str(node.args[0]).upper().strip()
            if txt:
                raw_s, _ = text_to_strokes(txt, 0.0, 0.0, 0.05, style=style)
                fitted = fit_strokes_to_box(raw_s, u0 + 0.02 * w_eff, ry0, u1 - 0.02 * w_eff, ry1, keep_aspect=True)
                strokes.extend(fitted)
        elif node.kind == "Row" and node.args and isinstance(node.args[0], list):
            items = [c for c in node.args[0] if isinstance(c, OpenUINode)]
            n_col = max(1, len(items))
            col_w = w_eff / n_col
            for c_i, item in enumerate(items):
                cx0 = u0 + c_i * col_w + 0.04 * col_w
                cx1 = u0 + (c_i + 1) * col_w - 0.04 * col_w
                if item.kind == "Checkbox":
                    lbl = str(item.args[0]).upper().strip() if item.args else "Y"
                    act = item.args[1] if len(item.args) > 1 and isinstance(item.args[1], OpenUIAction) else OpenUIAction("ToAssistant", lbl)
                    cb = min(0.78 * (ry1 - ry0), 0.42 * (cx1 - cx0))
                    ymid = 0.5 * (ry0 + ry1)
                    by0 = ymid - 0.5 * cb
                    strokes.append(_checkbox(cx0, by0, cb))
                    hitboxes.append(
                        HitBox(
                            widget_id=f"openui_cb_{r_i}_{c_i}",
                            kind="checkbox",
                            label=lbl,
                            action_prompt=act.payload,
                            u0=cx0 - 0.010,
                            v0=by0 - 0.010,
                            u1=cx0 + cb + 0.010,
                            v1=by0 + cb + 0.010,
                        )
                    )
                    tx0 = cx0 + cb + 0.10 * (cx1 - cx0)
                    raw_l, _ = text_to_strokes(lbl, 0.0, 0.0, 0.05, style=style)
                    fitted_l = fit_strokes_to_box(raw_l, tx0, by0, cx1, by0 + cb, keep_aspect=True)
                    strokes.extend(fitted_l)

    return DrawingTask(
        name="openui_lang_render",
        category="ui_card" if hitboxes else "font",
        strokes_uv_m=strokes,
        hitboxes=hitboxes,
        meta={"openui_lang": program},
    )
