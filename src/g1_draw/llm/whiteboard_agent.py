"""Live LLM -> Physical Whiteboard Visual Compiler (Gemini / Anthropic / Offline) for Burn The Chat.

Turns ANY natural-language prompt (plus optional live photo of the physical whiteboard for interactive
human-in-the-loop responses!) into crisp, high-legibility physical strokes sized to the robot's live
whiteboard dimensions, with instant PNG preview, MuJoCo sim execution, and direct G1 PC2 streaming.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple
import urllib.error
import urllib.request
import cv2
import numpy as np

from ..corpus.fonts import FontStyle, text_to_strokes
from ..corpus.svg_parser import BUILTIN_SVGS, fit_strokes_to_box, parse_svg_xml
from ..corpus.ui_widgets import (
    DrawingTask,
    HitBox,
    _arrow,
    _checkbox,
    _rounded_rect,
    build_openui_barchart_task,
    build_openui_card_task,
    build_openui_flowchart_task,
    optimize_stroke_order,
    plan_drawing_waypoints,
)
from .openui_lang import (
    OPENUI_INTRO_PROGRAM,
    OPENUI_TITLE_PROGRAM,
    compile_openui_lang_to_task,
)


SYSTEM_PROMPT = """You are the visual whiteboard brain of a real Unitree G1 humanoid robot with BrainCo Revo 2 hands entering the "Burn The Chat" hackathon.
Instead of replying with walls of chat text, you SKETCH crisp, punchy, legible visual responses directly onto a physical dry-erase whiteboard (typically 22x14 cm to 36x24 cm)!

Return ONLY a single valid JSON object (no markdown fences, no commentary) choosing the best visual layout for the user's request:

1) {"kind": "text", "lines": ["SHORT LINE 1", "LINE 2"], "style": "sans"}
   - Use for crisp headlines, answers, formulas, short greetings (<= 4 lines, <= 16 chars per line, UPPERCASE preferred for crisp marker legibility!).

2) {"kind": "flowchart", "title": "SHORT TITLE", "nodes": ["STEP1", "STEP2", "STEP3"], "loop_back": false}
   - Use for processes, architectures, pipelines, algorithms (2 to 4 short node labels, <= 7 chars each).

3) {"kind": "barchart", "title": "SHORT TITLE", "labels": ["A", "B", "C", "D"], "values": [0.4, 0.9, 0.6, 0.8]}
   - Use for comparisons, rankings, benchmarks, metrics (3 to 5 short labels <= 4 chars each).

4) {"kind": "card", "title": "SHORT TITLE", "subtitle": "PICK ONE:", "buttons": [["OPT A", "Action A"], ["OPT B", "Action B"]], "sketch": "robot"}
   - Use for interactive Burn-The-Chat UI menus where the human checks a physical box on the whiteboard!
   - "sketch" can be null, one of builtin icons ["robot", "rocket", "sun", "cloud_bolt", "house", "coffee", "star", "heart", "cat", "lightbulb", "space_scene"], OR a raw "<svg viewBox='0 0 100 100'>...</svg>" string!

5) {"kind": "table", "title": "SHORT TITLE", "headers": ["ITEM", "VAL"], "rows": [["A", "95%"], ["B", "82%"]]}
   - Use for structured comparisons (2-3 columns, 2-4 rows, short cells <= 7 chars).

6) {"kind": "svg", "caption": "SHORT CAPTION", "svg": "<svg viewBox='0 0 100 100'>...</svg>"}
   - Use when asked to draw an object, animal, scene, icon, diagram, or visual illustration!
   - IMPORTANT SVG RULES FOR A REAL ROBOT MARKER:
     * Use clean, simple line art ONLY (<path>, <line>, <circle>, <ellipse>, <rect>, <polyline>, <polygon>).
     * Keep to 6-22 clean strokes total so a real marker draws it cleanly in ~25-45 seconds!
     * NO filled blobs, NO tiny <3px jitter, NO <text> tags inside <svg> (put text in "caption" instead).
     * Keep all coordinates cleanly inside viewBox="0 0 100 100" (x,y in 8..92).

7) {"kind": "composite", "title": "SHORT HEADER", "bullets": ["POINT 1", "POINT 2", "POINT 3"], "checkboxes": ["YES", "NO"], "svg": "<svg viewBox='0 0 100 100'>...</svg>"}
   - Use for rich visual explanations combining a short title, 2-3 ultra-concise left-column bullets/equations (or checkboxes), and a clean right-column SVG sketch!

Always include a 1-sentence plain-text "spoken_summary" key explaining what you drew.
Keep ALL text super concise and uppercase/clean ASCII so a physical 2 mm whiteboard marker draws every single letter razor-sharp!"""


@dataclass
class WhiteboardPlan:
    prompt: str
    provider: str
    scene_json: Dict[str, Any]
    task: DrawingTask
    spoken_summary: str
    board_w: float
    board_h: float
    est_draw_secs: float
    n_strokes: int
    n_waypoints: int
    extra: Dict[str, Any] = field(default_factory=dict)


def _extract_json_object(raw: str) -> Dict[str, Any]:
    txt = raw.strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*", "", txt)
        txt = re.sub(r"\s*```$", "", txt)
    try:
        return json.loads(txt)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", txt, re.DOTALL)
        if m:
            return json.loads(m.group(0))
        raise


def _call_gemini(
    prompt: str,
    board_w: float,
    board_h: float,
    model: str = "gemini-2.5-flash",
    board_image_path: Optional[Path] = None,
    timeout_s: float = 25.0,
) -> Tuple[Dict[str, Any], str]:
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY / GOOGLE_API_KEY")

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    parts: List[Dict[str, Any]] = []
    if board_image_path is not None and board_image_path.exists():
        img_b64 = base64.b64encode(board_image_path.read_bytes()).decode("ascii")
        mime = "image/png" if board_image_path.suffix.lower() == ".png" else "image/jpeg"
        parts.append({"inline_data": {"mime_type": mime, "data": img_b64}})
        parts.append({"text": "Above is the live camera photo of the physical whiteboard right now."})

    parts.append(
        {
            "text": (
                f"Physical whiteboard writable area: {board_w*100:.0f} cm wide x {board_h*100:.0f} cm tall.\n"
                f"User prompt: {prompt}\n"
                "Return ONLY the single valid JSON scene object."
            )
        }
    )

    payload = {
        "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {
            "temperature": 0.4,
            "responseMimeType": "application/json",
            "maxOutputTokens": 1200,
        },
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    cand = data["candidates"][0]["content"]["parts"][0]["text"]
    return _extract_json_object(cand), f"gemini:{model}"


def _call_anthropic(
    prompt: str,
    board_w: float,
    board_h: float,
    model: str = "claude-3-5-haiku-latest",
    board_image_path: Optional[Path] = None,
    timeout_s: float = 25.0,
) -> Tuple[Dict[str, Any], str]:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("Missing ANTHROPIC_API_KEY")

    content: List[Dict[str, Any]] = []
    if board_image_path is not None and board_image_path.exists():
        img_b64 = base64.b64encode(board_image_path.read_bytes()).decode("ascii")
        mime = "image/png" if board_image_path.suffix.lower() == ".png" else "image/jpeg"
        content.append({"type": "image", "source": {"type": "base64", "media_type": mime, "data": img_b64}})
    content.append(
        {
            "type": "text",
            "text": (
                f"Physical whiteboard writable area: {board_w*100:.0f} cm wide x {board_h*100:.0f} cm tall.\n"
                f"User prompt: {prompt}\n"
                "Return ONLY the single valid JSON scene object."
            ),
        }
    )
    payload = {
        "model": model,
        "max_tokens": 1200,
        "system": SYSTEM_PROMPT,
        "messages": [{"role": "user", "content": content}],
    }
    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    txt = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
    return _extract_json_object(txt), f"anthropic:{model}"


def _load_dotenv_if_present() -> None:
    """Optionally load API keys from repo .env without overwriting existing shell env vars."""
    env_path = Path(__file__).resolve().parents[3] / ".env"
    if not env_path.exists():
        return
    try:
        for line in env_path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            k, v = k.strip(), v.strip().strip('"').strip("'")
            if k and k not in os.environ:
                os.environ[k] = v
    except Exception:
        pass


def _call_openai_compat(
    prompt: str,
    board_w: float,
    board_h: float,
    api_key: str,
    base_url: str,
    model: str,
    provider_tag: str,
    board_image_path: Optional[Path] = None,
    timeout_s: float = 25.0,
) -> Tuple[Dict[str, Any], str]:
    user_content: List[Dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                f"Physical whiteboard writable area: {board_w*100:.0f} cm wide x {board_h*100:.0f} cm tall.\n"
                f"User prompt: {prompt}\n"
                "Return ONLY the single valid JSON scene object."
            ),
        }
    ]
    if board_image_path is not None and board_image_path.exists():
        img_b64 = base64.b64encode(board_image_path.read_bytes()).decode("ascii")
        mime = "image/png" if board_image_path.suffix.lower() == ".png" else "image/jpeg"
        user_content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{img_b64}"}})
    payload = {
        "model": model,
        "temperature": 0.4,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
    }
    req = urllib.request.Request(
        base_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    txt = data["choices"][0]["message"]["content"]
    return _extract_json_object(txt), f"{provider_tag}:{model}"


def _call_ollama(
    prompt: str,
    board_w: float,
    board_h: float,
    model: str = "qwen2.5:7b",
    timeout_s: float = 25.0,
) -> Tuple[Dict[str, Any], str]:
    host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
    payload = {
        "model": model,
        "stream": False,
        "format": "json",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Physical whiteboard: {board_w*100:.0f}x{board_h*100:.0f}cm.\n"
                    f"User prompt: {prompt}\nReturn ONLY the valid JSON scene object."
                ),
            },
        ],
    }
    req = urllib.request.Request(
        f"{host}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return _extract_json_object(data["message"]["content"]), f"ollama:{model}"


def _offline_fallback_scene(prompt: str) -> Tuple[Dict[str, Any], str]:
    """Smart deterministic zero-network visual compiler (supports flowcharts, charts, tables, cards, SVGs & text)."""
    p = prompt.strip()
    pl = p.lower()
    # Explicit arrow syntax e.g. "A -> B -> C"
    if "->" in p and len(p) <= 60:
        nodes = [x.strip().upper()[:7] for x in p.split("->") if x.strip()][:4]
        if len(nodes) >= 2:
            return {
                "kind": "flowchart",
                "title": "FLOW",
                "nodes": nodes,
                "loop_back": "loop" in pl,
                "spoken_summary": f"Drawing flowchart: {' -> '.join(nodes)}.",
            }, "offline"
    if any(k in pl for k in ("openui_intro", "intro_menu", "start_menu")):
        return {
            "kind": "openui_lang",
            "program": OPENUI_INTRO_PROGRAM,
            "spoken_summary": "Rendering real OpenUI Lang menu: GO? [ ] Y  [ ] N.",
        }, "openui-lang"
    if "robotic" in pl and "renderer" in pl:
        return {
            "kind": "openui_lang",
            "program": OPENUI_TITLE_PROGRAM,
            "spoken_summary": "Rendering OpenUI Lang title screen: ROBOTIC RENDERER.",
        }, "openui-lang"
    if "root =" in p or ("Card(" in p and "Header(" in p):
        return {
            "kind": "openui_lang",
            "program": p,
            "spoken_summary": "Rendering raw OpenUI Lang program on physical whiteboard.",
        }, "openui-lang"
    for icon in BUILTIN_SVGS:
        if icon.replace("_", " ") in pl or icon in pl:
            cap = icon.upper().replace("_", " ")
            if "mars" in pl:
                cap = "LAUNCH MARS!"
            return {
                "kind": "svg",
                "caption": cap,
                "svg": BUILTIN_SVGS[icon],
                "spoken_summary": f"Drawing {icon} sketch with caption '{cap}'.",
            }, "offline"
    if any(k in pl for k in ("table", "vs ", "compare")):
        return {
            "kind": "table",
            "title": "COMPARE",
            "headers": ["MODE", "ERR"],
            "rows": [["BASE", "4.2MM"], ["RL V3", "0.3MM"]],
            "spoken_summary": "Drawing comparison table on the whiteboard.",
        }, "offline"
    if any(k in pl for k in ("flow", "pipeline", "diagram", "steps", "architecture", "ppo", "rl")):
        nodes = ["OBS", "PPO", "G1"] if ("ppo" in pl or "rl" in pl) else ["ASK", "LLM", "G1"]
        return {
            "kind": "flowchart",
            "title": "RL LOOP" if ("ppo" in pl or "rl" in pl) else "PIPELINE",
            "nodes": nodes,
            "loop_back": True,
            "spoken_summary": f"Drawing {' -> '.join(nodes)} flowchart with feedback loop.",
        }, "offline"
    if any(k in pl for k in ("menu", "choose", "card", "button", "checkbox", "pick one")):
        return {
            "kind": "card",
            "title": "BURN CHAT",
            "subtitle": "NEXT:",
            "buttons": [["DRAW", "Draw sketch"], ["CHART", "Draw chart"]],
            "sketch": "robot",
            "spoken_summary": "Drawing an interactive Burn The Chat OpenUI card.",
        }, "offline"
    if any(k in pl for k in ("chart", "graph", "bar", "score", "metric")):
        return {
            "kind": "barchart",
            "title": "SCORES",
            "labels": ["V1", "V2", "V3", "G1"],
            "values": [0.45, 0.78, 0.94, 0.98],
            "spoken_summary": "Drawing a comparison bar chart.",
        }, "offline"
    if any(k in pl for k in ("ui", "option")):
        return {
            "kind": "card",
            "title": "BURN CHAT",
            "subtitle": "NEXT:",
            "buttons": [["DRAW", "Draw sketch"], ["CHART", "Draw chart"]],
            "sketch": "robot",
            "spoken_summary": "Drawing an interactive Burn The Chat OpenUI card.",
        }, "offline"
    p_clean = re.sub(r"^(?:write|draw|say|print)\s*[:\-]\s*", "", p, flags=re.IGNORECASE).strip()
    words = re.sub(r"[^A-Za-z0-9!?.,:+/=\-\> ]+", "", p_clean or p).upper().strip() or "HI G1"
    tokens = words.split()
    lines: List[str] = []
    cur = ""
    for tok in tokens:
        if len(cur) + len(tok) + (1 if cur else 0) <= 13:
            cur = f"{cur} {tok}".strip()
        else:
            if cur:
                lines.append(cur)
            cur = tok[:13]
        if len(lines) >= 3:
            break
    if cur and len(lines) < 3:
        lines.append(cur)
    return {
        "kind": "text",
        "lines": lines or ["HI G1!"],
        "style": "sans",
        "spoken_summary": f"Writing '{' / '.join(lines)}' on the whiteboard.",
    }, "offline"


def _parse_any_svg_or_builtin(svg_or_name: Optional[str]) -> List[np.ndarray]:
    if not svg_or_name:
        return []
    s = str(svg_or_name).strip()
    if s in BUILTIN_SVGS:
        return parse_svg_xml(BUILTIN_SVGS[s])
    if "<svg" in s.lower():
        try:
            return parse_svg_xml(s)
        except Exception:
            # Try wrapping bare primitives if malformed header
            m = re.search(r"<svg[^>]*>.*</svg>", s, re.DOTALL | re.IGNORECASE)
            if m:
                try:
                    return parse_svg_xml(m.group(0))
                except Exception:
                    return []
    return []


def _sanitize_ascii(s: str, max_len: int = 24) -> str:
    clean = re.sub(r"[^A-Za-z0-9 !?.,:+/=\-\(\)\[\]%<>_*#]", "", str(s)).strip()
    return clean[:max_len]


def _build_table_task(
    canvas_w: float,
    canvas_h: float,
    title: str,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    font_style: FontStyle = "sans",
) -> DrawingTask:
    w_eff, h_eff = 0.84 * canvas_w, 0.82 * canvas_h
    u0, u1 = -0.5 * w_eff, 0.5 * w_eff
    v0, v1 = -0.5 * h_eff, 0.5 * h_eff
    strokes: List[np.ndarray] = []

    top_y = v1
    if title:
        th = min(0.14 * h_eff, (0.90 * w_eff) / max(len(title) * 0.90, 4.0))
        ts, _ = text_to_strokes(_sanitize_ascii(title, 18), u0 + 0.02 * w_eff, v1 - th, th, style=font_style)
        strokes.extend(ts)
        top_y = v1 - 1.35 * th

    ncols = max(1, min(4, len(headers) if headers else (len(rows[0]) if rows else 2)))
    all_rows = ([list(headers[:ncols])] if headers else []) + [list(r[:ncols]) for r in rows[:4]]
    nrows = max(1, len(all_rows))
    col_w = w_eff / ncols
    row_h = (top_y - v0) / nrows

    # Outer table frame + gridlines
    strokes.append(np.array([[u0, v0], [u1, v0], [u1, top_y], [u0, top_y], [u0, v0]], dtype=np.float64))
    for r_i in range(1, nrows):
        y = top_y - r_i * row_h
        strokes.append(np.array([[u0, y], [u1, y]], dtype=np.float64))
    for c_i in range(1, ncols):
        x = u0 + c_i * col_w
        strokes.append(np.array([[x, v0], [x, top_y]], dtype=np.float64))

    for r_i, row in enumerate(all_rows):
        ry_bot = top_y - (r_i + 1) * row_h
        for c_i, cell in enumerate(row):
            txt = _sanitize_ascii(cell, 9)
            if not txt:
                continue
            lh = min(0.50 * row_h, (0.82 * col_w) / max(len(txt) * 0.90, 2.0))
            cx = u0 + c_i * col_w + 0.08 * col_w
            cy = ry_bot + 0.5 * (row_h - lh)
            cs, _ = text_to_strokes(txt, cx, cy, lh, style=font_style)
            strokes.extend(cs)

    return DrawingTask(name="llm_table", category="ui_table", strokes_uv_m=strokes)


def _build_composite_task(
    canvas_w: float,
    canvas_h: float,
    title: str,
    bullets: Sequence[str],
    checkboxes: Sequence[str],
    svg_raw: Optional[str],
    font_style: FontStyle = "sans",
) -> DrawingTask:
    w_eff, h_eff = 0.84 * canvas_w, 0.82 * canvas_h
    u0, u1 = -0.5 * w_eff, 0.5 * w_eff
    v0, v1 = -0.5 * h_eff, 0.5 * h_eff
    strokes: List[np.ndarray] = []
    hitboxes: List[HitBox] = []

    top_y = v1
    if title:
        t_clean = _sanitize_ascii(title, 20)
        th = min(0.16 * h_eff, (0.92 * w_eff) / max(len(t_clean) * 0.88, 4.0))
        ts, _ = text_to_strokes(t_clean, u0 + 0.02 * w_eff, v1 - th, th, style=font_style)
        strokes.extend(ts)
        div_y = v1 - 1.25 * th
        strokes.append(np.array([[u0, div_y], [u1, div_y]], dtype=np.float64))
        top_y = div_y - 0.05 * h_eff

    svg_strokes = _parse_any_svg_or_builtin(svg_raw)
    has_svg = len(svg_strokes) > 0
    left_u1 = (u0 + 0.52 * w_eff) if has_svg else u1
    left_w = left_u1 - u0

    items = [("bullet", _sanitize_ascii(b, 16)) for b in bullets[:4] if str(b).strip()]
    items += [("check", _sanitize_ascii(c, 12)) for c in checkboxes[:3] if str(c).strip()]
    if items:
        row_h = (top_y - v0) / max(len(items), 1)
        for idx, (ikind, txt) in enumerate(items):
            y_mid = top_y - (idx + 0.55) * row_h
            if ikind == "check":
                cb = min(0.52 * row_h, 0.14 * h_eff)
                strokes.append(_checkbox(u0 + 0.02 * w_eff, y_mid - 0.5 * cb, cb))
                hitboxes.append(HitBox(f"cb_{idx}", "checkbox", txt, f"Selected {txt}", u0 + 0.02 * w_eff, y_mid - 0.5 * cb, u0 + 0.02 * w_eff + cb, y_mid + 0.5 * cb))
                tx = u0 + 0.02 * w_eff + cb + 0.03 * w_eff
                avail_w = max(left_u1 - tx - 0.02 * w_eff, 0.03)
                lh = min(cb * 0.90, avail_w / max(len(txt) * 0.90, 2.0))
                ls, _ = text_to_strokes(txt, tx, y_mid - 0.5 * lh, lh, style=font_style)
                strokes.extend(ls)
            else:
                line = f"- {txt}" if not txt.startswith("-") else txt
                lh = min(0.48 * row_h, 0.14 * h_eff, (0.94 * left_w) / max(len(line) * 0.90, 3.0))
                ls, _ = text_to_strokes(line, u0 + 0.02 * w_eff, y_mid - 0.5 * lh, lh, style=font_style)
                strokes.extend(ls)

    if has_svg:
        sk_u0 = u0 + 0.55 * w_eff
        strokes.extend(fit_strokes_to_box(svg_strokes, sk_u0, v0 + 0.03 * h_eff, u1 - 0.02 * w_eff, top_y, keep_aspect=True))

    return DrawingTask(name="llm_composite", category="ui_card", strokes_uv_m=strokes, hitboxes=hitboxes)


def compile_scene_json_to_task(scene: Dict[str, Any], board_w: float, board_h: float) -> DrawingTask:
    """Compile any LLM Whiteboard Scene JSON into exact board-meter strokes safely clamped inside the board."""
    kind = str(scene.get("kind", "text")).lower().strip()
    raw_style = str(scene.get("style", "sans")).lower().strip()
    style: FontStyle = raw_style if raw_style in ("sans", "serif", "italic", "bold", "hand") else "sans"

    if kind == "flowchart":
        nodes = [_sanitize_ascii(n, 8) for n in scene.get("nodes", ["ASK", "LLM", "G1"])[:4]]
        nodes = [n for n in nodes if n] or ["ASK", "UI", "G1"]
        task = build_openui_flowchart_task(board_w, board_h, nodes=nodes, font_style=style)
        strokes = list(task.strokes_uv_m)
        title = _sanitize_ascii(scene.get("title", ""), 18)
        if title:
            th = min(0.105 * board_h, (0.80 * board_w) / max(len(title) * 0.90, 4.0))
            ts, _ = text_to_strokes(title, -0.40 * board_w, 0.30 * board_h, th, style=style)
            strokes = ts + strokes
        if scene.get("loop_back") and len(nodes) >= 2:
            y_lp = -0.34 * board_h
            strokes.extend(_arrow((0.30 * board_w, y_lp), (-0.30 * board_w, y_lp), head=0.010))
        return DrawingTask(name="llm_flowchart", category="ui_flowchart", strokes_uv_m=strokes)

    if kind == "barchart":
        title = _sanitize_ascii(scene.get("title", "DATA"), 16)
        labels = [_sanitize_ascii(x, 4) for x in scene.get("labels", ["A", "B", "C", "D"])[:5]]
        vals_raw = scene.get("values", [0.4, 0.8, 0.6, 0.95])[: len(labels)]
        vals = [max(0.05, float(v)) for v in vals_raw]
        if not labels:
            labels, vals = ["A", "B", "C"], [0.4, 0.8, 0.6]
        return build_openui_barchart_task(board_w, board_h, title=title, labels=labels, values=vals, font_style=style)

    if kind == "openui_lang":
        prog = str(scene.get("program") or OPENUI_INTRO_PROGRAM)
        return compile_openui_lang_to_task(prog, board_w, board_h, style=style)

    if kind == "openui_intro":
        # Ultra-clean, large-font OpenUI interactive menu tailored for real Unitree G1 20x13cm whiteboard!
        # Layout: big title across top ("START?"), two large physical checkboxes ("[ ] YES", "[ ] NO") below.
        title = _sanitize_ascii(scene.get("title", "START?"), 10) or "START?"
        opts = [_sanitize_ascii(o, 6) for o in scene.get("options", ["YES", "NO"])[:2]]
        if len(opts) < 2:
            opts = ["YES", "NO"]
        next_map = scene.get("next_prompts", {"YES": "ROBOTIC\nRENDERER", "NO": "HI G1"})
        w_eff, h_eff = 0.88 * board_w, 0.86 * board_h
        u0, u1 = -0.5 * w_eff, 0.5 * w_eff
        v0, v1 = -0.5 * h_eff, 0.5 * h_eff
        strokes: List[np.ndarray] = []
        hitboxes: List[HitBox] = []

        # Row 1: Big bold title across top 40%
        th = min(0.32 * h_eff, (0.94 * w_eff) / max(len(title) * 0.86, 3.0))
        ts, tw = text_to_strokes(title, 0.0, 0.0, th, style=style)
        ts_fit = fit_strokes_to_box(ts, u0 + 0.02 * w_eff, v1 - 0.36 * h_eff, u1 - 0.02 * w_eff, v1, keep_aspect=True)
        strokes.extend(ts_fit)

        # Row 2 & Row 3: Two big side-by-side OR stacked physical checkboxes (stacked = bigger boxes & text!)
        row_h = 0.28 * h_eff
        cb = min(0.24 * h_eff, 0.16 * w_eff)
        for idx, opt in enumerate(opts):
            y_mid = v1 - 0.54 * h_eff - idx * (row_h + 0.04 * h_eff)
            bx0 = u0 + 0.06 * w_eff
            by0 = y_mid - 0.5 * cb
            strokes.append(_checkbox(bx0, by0, cb))
            hitboxes.append(
                HitBox(
                    f"opt_{idx}",
                    "checkbox",
                    opt,
                    str(next_map.get(opt, "ROBOTIC\nRENDERER")),
                    bx0 - 0.008,
                    by0 - 0.008,
                    bx0 + cb + 0.008,
                    by0 + cb + 0.008,
                )
            )
            tx0 = bx0 + cb + 0.06 * w_eff
            lh = min(cb * 0.96, (u1 - tx0 - 0.02 * w_eff) / max(len(opt) * 0.86, 2.0))
            ls, _ = text_to_strokes(opt, tx0, y_mid - 0.5 * lh, lh, style=style)
            strokes.extend(ls)

        return DrawingTask(name="openui_intro", category="ui_card", strokes_uv_m=strokes, hitboxes=hitboxes, meta={"next_map": next_map})

    if kind == "card":
        title = _sanitize_ascii(scene.get("title", "BURN CHAT"), 16)
        sub = _sanitize_ascii(scene.get("subtitle", "CHOOSE:"), 14)
        btns_raw = scene.get("buttons", [["YES", "Confirm"], ["NO", "Cancel"]])[:3]
        btns = [(_sanitize_ascii(b[0], 10), str(b[1]) if len(b) > 1 else str(b[0])) for b in btns_raw if b]
        sk = scene.get("sketch")
        if sk and isinstance(sk, str) and "<svg" in sk.lower():
            task = build_openui_card_task(board_w, board_h, title=title, subtitle=sub, buttons=btns, sketch_name=None, font_style=style)
            custom_svg = _parse_any_svg_or_builtin(sk)
            if custom_svg:
                w_eff, h_eff = 0.80 * board_w, 0.80 * board_h
                fitted = fit_strokes_to_box(
                    custom_svg, 0.08 * w_eff, -0.43 * h_eff, 0.45 * w_eff, 0.20 * h_eff, keep_aspect=True
                )
                task = DrawingTask(task.name, task.category, list(task.strokes_uv_m) + fitted, task.hitboxes)
            return task
        sk_name = sk if (isinstance(sk, str) and sk in BUILTIN_SVGS) else None
        return build_openui_card_task(board_w, board_h, title=title, subtitle=sub, buttons=btns, sketch_name=sk_name, font_style=style)

    if kind == "table":
        return _build_table_task(
            board_w,
            board_h,
            title=str(scene.get("title", "")),
            headers=scene.get("headers", ["COL1", "COL2"]),
            rows=scene.get("rows", [["A", "1"], ["B", "2"]]),
            font_style=style,
        )

    if kind == "svg":
        raw_strokes = _parse_any_svg_or_builtin(scene.get("svg") or scene.get("sketch"))
        if not raw_strokes:
            raw_strokes = parse_svg_xml(BUILTIN_SVGS["robot"])
        caption = _sanitize_ascii(scene.get("caption", ""), 20)
        w_eff, h_eff = 0.82 * board_w, 0.80 * board_h
        if caption:
            svg_box = fit_strokes_to_box(
                raw_strokes, -0.48 * w_eff, -0.32 * h_eff, 0.48 * w_eff, 0.48 * h_eff, keep_aspect=True
            )
            ch = min(0.14 * h_eff, (0.86 * w_eff) / max(len(caption) * 0.90, 4.0))
            cw = len(caption) * ch * 0.72 * 1.24 - ch * 0.72 * 0.24
            cs, _ = text_to_strokes(caption, -0.5 * min(cw, 0.86 * w_eff), -0.48 * h_eff, ch, style=style)
            return DrawingTask(name="llm_svg", category="svg", strokes_uv_m=svg_box + cs)
        svg_box = fit_strokes_to_box(
            raw_strokes, -0.48 * w_eff, -0.46 * h_eff, 0.48 * w_eff, 0.46 * h_eff, keep_aspect=True
        )
        return DrawingTask(name="llm_svg", category="svg", strokes_uv_m=svg_box)

    if kind == "composite":
        return _build_composite_task(
            board_w,
            board_h,
            title=str(scene.get("title", "")),
            bullets=scene.get("bullets", []),
            checkboxes=scene.get("checkboxes", []),
            svg_raw=scene.get("svg") or scene.get("sketch"),
            font_style=style,
        )

    # Default: clean multi-line text
    lines_raw = scene.get("lines")
    if isinstance(lines_raw, list) and lines_raw:
        txt = "\n".join(_sanitize_ascii(l, 18) for l in lines_raw[:4] if str(l).strip())
    else:
        txt = _sanitize_ascii(scene.get("text", "HELLO G1!"), 24)
    if not txt:
        txt = "HI G1!"
    raw_strokes, _ = text_to_strokes(txt, 0.0, 0.0, 0.06, style=style)
    fitted = fit_strokes_to_box(raw_strokes, -0.44 * board_w, -0.42 * board_h, 0.44 * board_w, 0.42 * board_h, keep_aspect=True)
    return DrawingTask(name="llm_text", category="font", strokes_uv_m=fitted, meta={"text": txt})


def _clamp_and_order_strokes(strokes: Sequence[np.ndarray], board_w: float, board_h: float) -> List[np.ndarray]:
    """Guarantee every point stays safely inside the writable whiteboard bounds + optimize stroke order."""
    u_lim = 0.44 * board_w
    v_lim = 0.43 * board_h
    cleaned: List[np.ndarray] = []
    for s in strokes:
        arr = np.asarray(s, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 2 or len(arr) < 2:
            continue
        arr = arr.copy()
        arr[:, 0] = np.clip(arr[:, 0], -u_lim, u_lim)
        arr[:, 1] = np.clip(arr[:, 1], -v_lim, v_lim)
        # Drop degenerate near-zero strokes (< 1.5 mm)
        if float(np.sum(np.linalg.norm(np.diff(arr, axis=0), axis=1))) >= 0.0015:
            cleaned.append(arr)
    return optimize_stroke_order(cleaned)


def plan_whiteboard_from_prompt(
    prompt: str,
    board_w: float = 0.24,
    board_h: float = 0.16,
    provider: str = "auto",
    model: Optional[str] = None,
    board_image_path: Optional[Path] = None,
) -> WhiteboardPlan:
    """Ask LLM (Gemini / OpenAI / OpenRouter / Anthropic / Ollama / offline) to design a whiteboard scene."""
    _load_dotenv_if_present()
    scene: Optional[Dict[str, Any]] = None
    used_provider = "offline"
    errors: List[str] = []

    order = [provider] if provider != "auto" else ["gemini", "openai", "openrouter", "anthropic", "ollama", "offline"]
    for prov in order:
        try:
            if prov == "gemini":
                scene, used_provider = _call_gemini(
                    prompt, board_w, board_h, model=model or "gemini-2.5-flash", board_image_path=board_image_path
                )
                break
            elif prov == "openai":
                key = os.environ.get("OPENAI_API_KEY")
                if not key:
                    raise RuntimeError("Missing OPENAI_API_KEY")
                scene, used_provider = _call_openai_compat(
                    prompt, board_w, board_h, key, "https://api.openai.com/v1/chat/completions",
                    model or "gpt-4o-mini", "openai", board_image_path=board_image_path,
                )
                break
            elif prov == "openrouter":
                key = os.environ.get("OPENROUTER_API_KEY")
                if not key:
                    raise RuntimeError("Missing OPENROUTER_API_KEY")
                scene, used_provider = _call_openai_compat(
                    prompt, board_w, board_h, key, "https://openrouter.ai/api/v1/chat/completions",
                    model or "google/gemini-2.5-flash", "openrouter", board_image_path=board_image_path,
                )
                break
            elif prov == "anthropic":
                scene, used_provider = _call_anthropic(
                    prompt, board_w, board_h, model=model or "claude-3-5-haiku-latest", board_image_path=board_image_path
                )
                break
            elif prov == "ollama":
                scene, used_provider = _call_ollama(prompt, board_w, board_h, model=model or "qwen2.5:7b", timeout_s=4.0)
                break
            elif prov == "offline":
                scene, used_provider = _offline_fallback_scene(prompt)
                break
        except Exception as exc:
            errors.append(f"{prov}: {exc}")

    if scene is None:
        scene, used_provider = _offline_fallback_scene(prompt)

    raw_task = compile_scene_json_to_task(scene, board_w, board_h)
    ordered = _clamp_and_order_strokes(raw_task.strokes_uv_m, board_w, board_h)
    task = DrawingTask(raw_task.name, raw_task.category, ordered, raw_task.hitboxes, raw_task.meta)
    wps = plan_drawing_waypoints(task.strokes_uv_m, step_m=0.0018, pen_up_z_m=0.026, touch_down_steps=5, lift_off_steps=5, travel_step_m=0.011)
    est_secs = len(wps) * 0.022  # ~50 Hz real G1 tracking pace
    summary = str(scene.get("spoken_summary") or f"Compiled {task.name} ({len(ordered)} strokes, ~{est_secs:.0f}s).")
    return WhiteboardPlan(
        prompt=prompt,
        provider=used_provider,
        scene_json=scene,
        task=task,
        spoken_summary=summary,
        board_w=board_w,
        board_h=board_h,
        est_draw_secs=est_secs,
        n_strokes=len(ordered),
        n_waypoints=len(wps),
        extra={"fallback_errors": errors} if errors else {},
    )


def save_task_strokes_json(plan: WhiteboardPlan, out_path: Path) -> Path:
    """Export compiled strokes to lightweight JSON for direct streaming to G1 PC2 (`draw:file:<path>`)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "name": plan.task.name,
        "prompt": plan.prompt,
        "provider": plan.provider,
        "spoken_summary": plan.spoken_summary,
        "board_w": float(plan.board_w),
        "board_h": float(plan.board_h),
        "n_strokes": plan.n_strokes,
        "n_waypoints": plan.n_waypoints,
        "est_draw_secs": round(plan.est_draw_secs, 1),
        "strokes": [[[round(float(p[0]), 5), round(float(p[1]), 5)] for p in s] for s in plan.task.strokes_uv_m],
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path


def render_task_preview_png(plan: WhiteboardPlan, out_png: Path, width_px: int = 840) -> Path:
    """Render a crisp whiteboard preview PNG showing exact planned ink strokes, pen-up travel, and header."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    aspect = plan.board_h / max(plan.board_w, 1e-4)
    inner_w = width_px - 40
    inner_h = max(240, int(round(inner_w * aspect)))
    img_h = inner_h + 96
    canvas = np.full((img_h, width_px, 3), 236, dtype=np.uint8)

    # Top banner
    canvas[0:52, :] = np.array([24, 28, 36], dtype=np.uint8)
    hdr = f"BURN THE CHAT | {plan.provider} | {plan.n_strokes} strokes (~{plan.est_draw_secs:.0f}s) | {plan.board_w*100:.0f}x{plan.board_h*100:.0f}cm"
    cv2.putText(canvas, hdr, (16, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (90, 225, 255), 1, cv2.LINE_AA)
    prompt_line = f"Prompt: {plan.prompt[:82]}"
    cv2.putText(canvas, prompt_line, (16, 43), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (225, 230, 238), 1, cv2.LINE_AA)

    # Whiteboard frame & interior
    x0, y0 = 20, 66
    x1, y1 = x0 + inner_w, y0 + inner_h
    cv2.rectangle(canvas, (x0 - 4, y0 - 4), (x1 + 4, y1 + 4), (70, 75, 85), -1)
    cv2.rectangle(canvas, (x0, y0), (x1, y1), (250, 251, 253), -1)

    def _to_px(u: float, v: float) -> Tuple[int, int]:
        px = int(round(x0 + (u / plan.board_w + 0.5) * inner_w))
        py = int(round(y0 + (0.5 - v / plan.board_h) * inner_h))
        return px, py

    # Faint pen-up air travel paths
    prev_end = None
    for s in plan.task.strokes_uv_m:
        if prev_end is not None:
            cv2.line(canvas, _to_px(*prev_end), _to_px(*s[0]), (210, 232, 245), 1, cv2.LINE_AA)
        prev_end = s[-1]

    # Crisp dark-navy dry-erase marker strokes
    thick = max(2, int(round(inner_w * (0.0022 / max(plan.board_w, 0.10)))))
    for s in plan.task.strokes_uv_m:
        pts = np.array([_to_px(p[0], p[1]) for p in s], dtype=np.int32)
        cv2.polylines(canvas, [pts], isClosed=False, color=(90, 38, 18), thickness=thick, lineType=cv2.LINE_AA)

    cv2.imwrite(str(out_png), canvas)
    return out_png
