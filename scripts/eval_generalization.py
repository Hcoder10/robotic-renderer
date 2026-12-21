#!/usr/bin/env python3
"""Comprehensive Showcase + Unseen Generalization Evaluation Harness (Free-Base 29-DOF G1).

Evaluates a drawing policy (or baseline controller) across:
  - 3 core showcase tasks (low flat whiteboard + Expo, wall whiteboard + slim, loose paper + pencil)
  - 5 UNSEEN held-out generalization tasks spanning novel text, equations, tables, flowcharts,
    freehand sketches, varied board heights (0.58-1.14 m), varied tilts (0.0-1.55 rad),
    varied yaws (-0.16..+0.16 rad), and all 3 marker/pencil grasp classes!
  - Optional `--dr` domain-randomized stress pass (board pose error, friction, PD, grip variation).

Exports:
  - `blind/blind_01.png .. blind_08.png` (ONLY pure physical ink canvas, NO headers/targets/names!)
  - `compare/<name>_compare.png` (3-panel engineering diagnostic)
  - `metrics.json` (full structured results)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from g1_draw.control.surface_actions import erase_whiteboard_region, replace_paper_sheet
from g1_draw.control.wbc_balance import G1DrawWBCController, default_wbc_ckpt_path
from g1_draw.corpus.fonts import text_to_strokes
from g1_draw.corpus.svg_parser import BUILTIN_SVGS, fit_strokes_to_box, parse_svg_xml
from g1_draw.corpus.ui_widgets import (
    DrawingTask,
    _arrow,
    _checkbox,
    _rounded_rect,
    build_openui_barchart_task,
    build_openui_card_task,
    build_openui_flowchart_task,
)
from g1_draw.rl.drawing_env_v4 import DrawV4Config, G1ZeroDotDrawEnv
from g1_draw.sim.configs import TOOLS, SurfaceConfig, ToolConfig, revo2_grasp_profile, select_grasp_for_diameter
from train_draw_v4 import DrawActorCritic, RunningMeanStd


def _make_tool(kind: str, diam_mm: float) -> ToolConfig:
    bt = TOOLS[kind]
    gs = select_grasp_for_diameter(diam_mm)
    return ToolConfig(**{
        **bt.__dict__,
        "barrel_radius": diam_mm / 2000.0,
        "grasp_style": gs,
        "revo2_grasp_q": revo2_grasp_profile(gs, diam_mm),
    })


def build_unseen_equation_task(w: float, h: float) -> DrawingTask:
    """Unseen physics equations + boxed formula + arrow."""
    w_eff, h_eff = 0.80 * w, 0.78 * h
    u0, u1 = -0.5 * w_eff, 0.5 * w_eff
    v0, v1 = -0.5 * h_eff, 0.5 * h_eff
    strokes: List[np.ndarray] = []
    # Header line
    th = min(0.18 * h_eff, 0.028)
    s1, _ = text_to_strokes("PHYSICS LAB", u0 + 0.04 * w_eff, v1 - 1.1 * th, th, style="sans")
    strokes.extend(s1)
    # Underline
    uy = v1 - 1.35 * th
    strokes.append(np.array([[u0 + 0.02 * w_eff, uy], [u1 - 0.02 * w_eff, uy]], dtype=np.float64))
    # Formula 1 centered cleanly inside box with generous vertical margin (ZERO border collision!)
    eq_h = min(0.15 * h_eff, 0.024)
    box_hi = uy - 0.07 * h_eff
    box_lo = box_hi - (eq_h + 0.12 * h_eff)
    strokes.append(_rounded_rect(u0 + 0.04 * w_eff, box_lo, u1 - 0.04 * w_eff, box_hi, r=0.007))
    eq_y1 = 0.5 * (box_lo + box_hi) - 0.5 * eq_h
    s2, _ = text_to_strokes("F = M * A", u0 + 0.14 * w_eff, eq_y1, eq_h, style="sans")
    strokes.extend(s2)
    # Formula 2 below with true raised superscript 2 (`E = MC²`)!
    eq_y2 = v0 + 0.10 * h_eff
    s3, sz3 = text_to_strokes("E = MC", u0 + 0.16 * w_eff, eq_y2, eq_h, style="sans")
    strokes.extend(s3)
    # sz3 = (u_min, v_min, u_max, v_max) -> place superscript 2 cleanly right of u_max!
    s3_sup, _ = text_to_strokes("2", float(sz3[2]) + 0.16 * eq_h, eq_y2 + 0.46 * eq_h, 0.58 * eq_h, style="sans")
    strokes.extend(s3_sup)
    strokes.extend(_arrow((u0 + 0.04 * w_eff, eq_y2 + 0.5 * eq_h), (u0 + 0.13 * w_eff, eq_y2 + 0.5 * eq_h), head=0.009))
    return DrawingTask(name="unseen_physics_eq", category="unseen_eq", strokes_uv_m=strokes, meta={"gt_text": "PHYSICS LAB | F = M * A | -> E = MC2"})


def build_unseen_table_task(w: float, h: float) -> DrawingTask:
    """Unseen 2-column structured table with headers & numbers."""
    w_eff, h_eff = 0.80 * w, 0.78 * h
    u0, u1 = -0.5 * w_eff, 0.5 * w_eff
    v0, v1 = -0.5 * h_eff, 0.5 * h_eff
    col_x = u0 + 0.58 * w_eff
    row_ys = [v1, v1 - 0.34 * h_eff, v1 - 0.67 * h_eff, v0]
    strokes: List[np.ndarray] = [
        _rounded_rect(u0, v0, u1, v1, r=0.006),
        np.array([[col_x, v0], [col_x, v1]], dtype=np.float64),
        np.array([[u0, row_ys[1]], [u1, row_ys[1]]], dtype=np.float64),
        np.array([[u0, row_ys[2]], [u1, row_ys[2]]], dtype=np.float64),
    ]
    rows = [("ITEM", "QTY"), ("PEN", "3"), ("PAD", "2")]
    cell_h = 0.33 * h_eff
    th = min(0.55 * cell_h, 0.024)
    for idx, (c0, c1) in enumerate(rows):
        yc = 0.5 * (row_ys[idx] + row_ys[idx + 1]) - 0.5 * th
        s_left, _ = text_to_strokes(c0, u0 + 0.07 * w_eff, yc, th, style="sans")
        s_right, _ = text_to_strokes(c1, col_x + 0.08 * w_eff, yc, th, style="sans")
        strokes.extend(s_left)
        strokes.extend(s_right)
    return DrawingTask(name="unseen_table", category="unseen_table", strokes_uv_m=strokes, meta={"gt_text": "Table: ITEM|QTY, PEN|3, PAD|2"})


def build_unseen_house_task(w: float, h: float) -> DrawingTask:
    """Unseen geometric house + sun + caption on loose paper."""
    w_eff, h_eff = 0.80 * w, 0.78 * h
    u0, u1 = -0.5 * w_eff, 0.5 * w_eff
    v0, v1 = -0.5 * h_eff, 0.5 * h_eff
    strokes: List[np.ndarray] = []
    # Title
    th = min(0.16 * h_eff, 0.024)
    s_t, _ = text_to_strokes("HOME 2026", u0 + 0.06 * w_eff, v1 - 1.05 * th, th, style="sans")
    strokes.extend(s_t)
    # House body (left-center)
    hx0, hx1 = u0 + 0.10 * w_eff, u0 + 0.56 * w_eff
    hy0, hy1 = v0 + 0.06 * h_eff, v0 + 0.48 * h_eff
    roof_y = v0 + 0.72 * h_eff
    strokes.append(np.array([[hx0, hy0], [hx1, hy0], [hx1, hy1], [hx0, hy1], [hx0, hy0]], dtype=np.float64))
    strokes.append(np.array([[hx0 - 0.03 * w_eff, hy1], [0.5 * (hx0 + hx1), roof_y], [hx1 + 0.03 * w_eff, hy1]], dtype=np.float64))
    # Door
    dx0, dx1 = 0.5 * (hx0 + hx1) - 0.06 * w_eff, 0.5 * (hx0 + hx1) + 0.06 * w_eff
    strokes.append(np.array([[dx0, hy0], [dx0, hy0 + 0.22 * h_eff], [dx1, hy0 + 0.22 * h_eff], [dx1, hy0]], dtype=np.float64))
    # Sun circle (right, cleanly clear of HOME 2026 title above)
    scx, scy = u1 - 0.16 * w_eff, v0 + 0.48 * h_eff
    sr = min(0.095 * w_eff, 0.12 * h_eff)
    ang = np.linspace(0.0, 2.0 * np.pi, 24)
    strokes.append(np.column_stack([scx + sr * np.cos(ang), scy + sr * np.sin(ang)]))
    # 4 cardinal sun rays
    for a in (0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi):
        strokes.append(np.array([
            [scx + 1.3 * sr * np.cos(a), scy + 1.3 * sr * np.sin(a)],
            [scx + 1.85 * sr * np.cos(a), scy + 1.85 * sr * np.sin(a)],
        ], dtype=np.float64))
    return DrawingTask(name="unseen_house_sketch", category="unseen_sketch", strokes_uv_m=strokes, meta={"gt_text": "HOME 2026 + house with door + sun"})


def build_unseen_checklist_task(w: float, h: float) -> DrawingTask:
    """Unseen greeting + two checkboxes on angled board."""
    w_eff, h_eff = 0.80 * w, 0.78 * h
    u0, u1 = -0.5 * w_eff, 0.5 * w_eff
    v0, v1 = -0.5 * h_eff, 0.5 * h_eff
    strokes: List[np.ndarray] = []
    th = min(0.18 * h_eff, 0.028)
    s1, _ = text_to_strokes("HELLO G1", u0 + 0.06 * w_eff, v1 - 1.15 * th, th, style="sans")
    strokes.extend(s1)
    cb = min(0.19 * h_eff, 0.030)
    for idx, lbl in enumerate(("YES", "NO")):
        vy = v0 + (0.44 - idx * 0.34) * h_eff
        strokes.append(_checkbox(u0 + 0.08 * w_eff, vy, cb))
        ls, _ = text_to_strokes(lbl, u0 + 0.12 * w_eff + cb, vy + 0.08 * cb, cb * 0.85, style="sans")
        strokes.extend(ls)
    return DrawingTask(name="unseen_checklist", category="unseen_checklist", strokes_uv_m=strokes, meta={"gt_text": "HELLO G1 | [ ] YES | [ ] NO"})


def get_scenarios(include_showcase: bool = True, include_unseen: bool = True) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    if include_showcase:
        items.extend([
            dict(
                idx=1, name="showcase_low56_expo", split="showcase",
                surface=SurfaceConfig(kind="flat_whiteboard", width=0.28, height=0.19, center=(0.34, -0.06, 0.56), tilt_from_vertical_rad=1.52, yaw_rad=0.10),
                tool=_make_tool("dry_erase", 18.0),
                task=build_openui_card_task(0.28, 0.19, title="BURN CHAT", subtitle="PICK ONE:", buttons=[("DRAW", "A"), ("ERASE", "B")], sketch_name="robot"),
                gt="Card border | BURN CHAT | PICK ONE: | [ ] DRAW | [ ] ERASE | robot face",
                do_erase=True, do_swap=False,
            ),
            dict(
                idx=2, name="showcase_wall102_slim", split="showcase",
                surface=SurfaceConfig(kind="whiteboard", width=0.38, height=0.26, center=(0.42, -0.05, 1.02), tilt_from_vertical_rad=0.05, yaw_rad=-0.12),
                tool=_make_tool("dry_erase", 11.8),
                task=build_openui_flowchart_task(0.38, 0.26, nodes=["OBS", "RL", "G1"]),
                gt="Flowchart: [OBS] -> [RL] -> [G1]",
                do_erase=True, do_swap=False,
            ),
            dict(
                idx=3, name="showcase_paper72_pencil", split="showcase",
                surface=SurfaceConfig(kind="paper_desk", width=0.26, height=0.19, center=(0.35, -0.05, 0.72), tilt_from_vertical_rad=1.55, yaw_rad=0.06, desk_friction_mu=0.18),
                tool=_make_tool("pencil", 7.6),
                task=build_openui_barchart_task(0.26, 0.19, title="G1 V4", labels=["V1", "V2", "V3", "V4"], values=[0.42, 0.70, 0.86, 0.98]),
                gt="Bar chart: title G1 V4 | 4 rising bars labeled V1 V2 V3 V4",
                do_erase=False, do_swap=True,
            ),
        ])
    if include_unseen:
        items.extend([
            dict(
                idx=4, name="unseen_easel84_eq", split="unseen",
                surface=SurfaceConfig(kind="whiteboard", width=0.34, height=0.23, center=(0.39, -0.05, 0.86), tilt_from_vertical_rad=0.45, yaw_rad=0.08),
                tool=_make_tool("dry_erase", 11.2),
                task=build_unseen_equation_task(0.34, 0.23),
                gt="PHYSICS LAB | [F = M * A] | -> E = MC2",
                do_erase=False, do_swap=False,
            ),
            dict(
                idx=5, name="unseen_desk62_table", split="unseen",
                surface=SurfaceConfig(kind="flat_whiteboard", width=0.28, height=0.19, center=(0.34, -0.05, 0.62), tilt_from_vertical_rad=1.48, yaw_rad=-0.08),
                tool=_make_tool("dry_erase", 16.8),
                task=build_unseen_table_task(0.28, 0.19),
                gt="2x3 Table: ITEM|QTY, PEN|3, PAD|2",
                do_erase=True, do_swap=False,
            ),
            dict(
                idx=6, name="unseen_wall112_flow", split="unseen",
                surface=SurfaceConfig(kind="whiteboard", width=0.36, height=0.24, center=(0.41, -0.04, 1.12), tilt_from_vertical_rad=0.02, yaw_rad=0.14),
                tool=_make_tool("dry_erase", 16.0),
                task=build_openui_flowchart_task(0.36, 0.24, nodes=["SEE", "ACT", "WIN"]),
                gt="Flowchart: [SEE] -> [ACT] -> [WIN]",
                do_erase=False, do_swap=False,
            ),
            dict(
                idx=7, name="unseen_paper75_house", split="unseen",
                surface=SurfaceConfig(kind="paper_desk", width=0.26, height=0.19, center=(0.35, -0.05, 0.75), tilt_from_vertical_rad=1.55, yaw_rad=-0.05, desk_friction_mu=0.17),
                tool=_make_tool("pencil", 7.2),
                task=build_unseen_house_task(0.26, 0.19),
                gt="HOME 2026 + house with pitched roof & door + sun with 4 rays",
                do_erase=False, do_swap=True,
            ),
            dict(
                idx=8, name="unseen_tilt94_check", split="unseen",
                surface=SurfaceConfig(kind="whiteboard", width=0.32, height=0.22, center=(0.40, -0.06, 0.94), tilt_from_vertical_rad=0.25, yaw_rad=-0.10),
                tool=_make_tool("dry_erase", 10.6),
                task=build_unseen_checklist_task(0.32, 0.22),
                gt="HELLO G1 | [ ] YES | [ ] NO",
                do_erase=False, do_swap=False,
            ),
        ])
    return items


def _run_one(job: Dict[str, Any]) -> Dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    t0 = time.time()
    sc = job["scenario"]
    ckpt_path = job["ckpt"]
    wbc_ckpt = job["wbc_ckpt"]
    out_dir = Path(job["out_dir"])
    use_dr = bool(job["dr"])
    do_actions = bool(job["do_actions"])
    seed = int(job["seed"]) + int(sc["idx"]) * 13

    wbc = G1DrawWBCController(ckpt_path=Path(wbc_ckpt) if wbc_ckpt else None, device="cpu")
    cfg = DrawV4Config(
        fix_pelvis_base=False,
        wbc_ckpt_path=wbc_ckpt,
        domain_randomize=use_dr,
        visual_servo_prob=1.0,  # head camera is active (with 10% per-tick dropout + 0.6mm noise + 1-tick delay under DR!)
        max_steps=13000,
    )
    env = G1ZeroDotDrawEnv(cfg=cfg, seed=seed, wbc_controller=wbc)

    policy = None
    obs_rms = None
    if ckpt_path and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        obs_dim = int(ck.get("obs_dim", env.obs_dim))
        act_dim = int(ck.get("act_dim", env.act_dim))
        hidden = int(ck.get("hidden", 256))
        policy = DrawActorCritic(obs_dim, act_dim, hidden=hidden)
        policy.load_state_dict(ck["policy"] if "policy" in ck else ck["model"])
        policy.eval()
        obs_rms = RunningMeanStd(obs_dim)
        obs_rms.load_state_dict(ck["obs_rms"])

    obs, _ = env.reset(seed=seed, surface=sc["surface"], tool=sc["tool"], task=sc["task"])
    import mujoco as _mj
    _lf_id = _mj.mj_name2id(env.sim.model, _mj.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
    _rf_id = _mj.mj_name2id(env.sim.model, _mj.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
    _lf0 = env.sim.data.xpos[_lf_id].copy()
    _rf0 = env.sim.data.xpos[_rf_id].copy()

    done = False
    info: Dict[str, Any] = {}
    steps = 0
    foot_draw = 0.0
    paper_drift_mm = 0.0
    while not done:
        if policy is not None and obs_rms is not None:
            with torch.no_grad():
                on = torch.from_numpy(obs_rms.normalize(obs)).unsqueeze(0)
                act = policy.act_deterministic(on).squeeze(0).numpy()
        else:
            act = np.zeros(env.act_dim, dtype=np.float32)
        obs, _r, term, trunc, info = env.step(act)
        steps += 1
        paper_drift_mm = max(paper_drift_mm, float(info.get("paper_drift_mm", 0.0)))
        _fl = float(np.hypot(*(env.sim.data.xpos[_lf_id][:2] - _lf0[:2])) * 1000.0)
        _fr = float(np.hypot(*(env.sim.data.xpos[_rf_id][:2] - _rf0[:2])) * 1000.0)
        foot_draw = max(foot_draw, _fl, _fr)
        done = bool(term or trunc)

    foot_draw = max(foot_draw, float(info.get("max_foot_move_mm", 0.0)))
    m = env.sim.canvas.compute_metrics()
    fallen_draw = bool(env.sim.is_fallen() or info.get("fallen", False))
    finished_draw = bool(info.get("finished", 0.0) > 0.5)
    e_grasp_mm = float(info.get("e_grasp_rms_mm", 0.0))
    e_track_mm = float(info.get("e_track_rms_mm", 0.0))

    # Save STRICTLY BLIND ink-only PNG (zero headers, zero target, zero scenario name!)
    blind_dir = out_dir / "blind"
    comp_dir = out_dir / "compare"
    blind_dir.mkdir(parents=True, exist_ok=True)
    comp_dir.mkdir(parents=True, exist_ok=True)

    blind_path = blind_dir / f"blind_{sc['idx']:02d}.png"
    cv2.imwrite(str(blind_path), cv2.cvtColor(env.sim.canvas.rgb.copy(), cv2.COLOR_RGB2BGR))

    comp_img = env.sim.canvas.make_comparison_image()
    comp_path = comp_dir / f"{sc['idx']:02d}_{sc['name']}_compare.png"
    cv2.imwrite(str(comp_path), cv2.cvtColor(comp_img, cv2.COLOR_RGB2BGR))

    erased_frac = 0.0
    swapped = False
    fallen_action = False
    foot_total = foot_draw
    if do_actions and not fallen_draw:
        if sc["do_erase"]:
            rem = float(erase_whiteboard_region(env.sim, env.ik, impedance=env.impedance))
            erased_frac = max(0.0, 1.0 - rem)
            fallen_action = bool(env.sim.is_fallen())
        elif sc["do_swap"]:
            swapped = bool(replace_paper_sheet(env.sim, env.ik))
            fallen_action = bool(env.sim.is_fallen())
        _fl2 = float(np.hypot(*(env.sim.data.xpos[_lf_id][:2] - _lf0[:2])) * 1000.0)
        _fr2 = float(np.hypot(*(env.sim.data.xpos[_rf_id][:2] - _rf0[:2])) * 1000.0)
        foot_total = max(foot_total, _fl2, _fr2)

    env.close()
    dt = time.time() - t0
    return dict(
        idx=sc["idx"],
        name=sc["name"],
        split=sc["split"],
        gt=sc["gt"],
        surface_kind=sc["surface"].kind,
        surface_z=sc["surface"].center[2],
        surface_tilt_rad=sc["surface"].tilt_from_vertical_rad,
        tool_diam_mm=round(sc["tool"].barrel_radius * 2000.0, 1),
        grasp_style=sc["tool"].grasp_style,
        chamfer_mm=round(float(m.chamfer_mm), 3),
        recall_1_5mm=round(float(m.target_recall_1_5mm), 4),
        recall_3mm=round(float(m.target_recall_3mm), 4),
        precision_1_5mm=round(float(m.ink_precision_1_5mm), 4),
        iou=round(float(m.iou), 4),
        continuity=round(float(m.stroke_continuity), 4),
        mid_drops=int(m.mid_stroke_drops),
        dot_frag=round(float(m.dot_fragmentation), 2),
        smudge_ratio=round(float(m.smudge_ratio), 4),
        paper_drift_mm=round(paper_drift_mm, 2),
        foot_draw_mm=round(foot_draw, 1),
        foot_total_mm=round(foot_total, 1),
        erased_frac=round(erased_frac, 4),
        swapped=swapped,
        fallen=bool(fallen_draw or fallen_action),
        finished=finished_draw,
        e_grasp_rms_mm=round(e_grasp_mm, 2),
        e_track_rms_mm=round(e_track_mm, 2),
        steps=steps,
        wall_s=round(dt, 1),
        blind_png=str(blind_path),
        compare_png=str(comp_path),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="outputs/rl_draw_v5/best.pt")
    p.add_argument("--wbc-ckpt", default=None)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=777)
    p.add_argument("--dr", action="store_true", help="Enable domain randomization during evaluation")
    p.add_argument("--no-actions", action="store_true", help="Skip erase/swap post-actions")
    p.add_argument("--unseen-only", action="store_true")
    args = p.parse_args()

    wbc_ckpt = args.wbc_ckpt or str(default_wbc_ckpt_path())
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scenarios = get_scenarios(include_showcase=not args.unseen_only, include_unseen=True)

    jobs = [
        dict(
            scenario=sc,
            ckpt=args.ckpt if args.ckpt and args.ckpt.lower() != "none" else None,
            wbc_ckpt=wbc_ckpt,
            out_dir=str(out_dir),
            dr=args.dr,
            do_actions=not args.no_actions,
            seed=args.seed,
        )
        for sc in scenarios
    ]

    t0 = time.time()
    n_workers = min(args.workers, len(jobs))
    results: List[Dict[str, Any]] = []
    if n_workers <= 1:
        for j in jobs:
            results.append(_run_one(j))
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
            futs = [ex.submit(_run_one, j) for j in jobs]
            for f in concurrent.futures.as_completed(futs):
                results.append(f.result())

    results.sort(key=lambda r: r["idx"])
    total_s = time.time() - t0
    summary = {
        "ckpt": args.ckpt,
        "dr": args.dr,
        "total_wall_s": round(total_s, 1),
        "n_scenarios": len(results),
        "n_fallen": sum(1 for r in results if r["fallen"]),
        "mean_chamfer_mm": round(float(np.mean([r["chamfer_mm"] for r in results])), 3),
        "mean_recall_1_5mm": round(float(np.mean([r["recall_1_5mm"] for r in results])), 4),
        "mean_recall_3mm": round(float(np.mean([r["recall_3mm"] for r in results])), 4),
        "mean_continuity": round(float(np.mean([r["continuity"] for r in results])), 4),
        "mean_smudge": round(float(np.mean([r["smudge_ratio"] for r in results])), 4),
        "max_foot_mm": round(float(max(r["foot_total_mm"] for r in results)), 1),
        "results": results,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n=== GENERALIZATION EVAL (dr={args.dr}, total={total_s:.1f}s) ===")
    for r in results:
        print(
            f"[{r['idx']:02d}] {r['name']:24s} ({r['split']:8s}) "
            f"chamf={r['chamfer_mm']:.2f}mm rec1.5={r['recall_1_5mm']*100:4.1f}% "
            f"prec1.5={r['precision_1_5mm']*100:4.1f}% cont={r['continuity']*100:4.1f}% "
            f"smg={r['smudge_ratio']*100:4.1f}% grsp={r['e_grasp_rms_mm']:.1f} trk={r['e_track_rms_mm']:.1f} "
            f"pdr={r['paper_drift_mm']:.1f}mm foot={r['foot_draw_mm']:.1f}/{r['foot_total_mm']:.1f}mm "
            f"er={r['erased_frac']*100:4.1f}% fin={int(r['finished'])} fell={r['fallen']}"
        )
    print(
        f"SUMMARY: fell={summary['n_fallen']}/{summary['n_scenarios']} "
        f"mean_chamf={summary['mean_chamfer_mm']:.2f}mm "
        f"mean_rec1.5={summary['mean_recall_1_5mm']*100:.1f}% "
        f"max_foot={summary['max_foot_mm']:.1f}mm"
    )


if __name__ == "__main__":
    main()
