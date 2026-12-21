#!/usr/bin/env python3
"""Brand-New Held-Out Unseen Generalization Suite (6 Never-Before-Seen Diagrams/Text + Varied Tools/Boards).

Used for:
  1. True out-of-distribution blind legibility testing by GPT-6.3-Astra (zero overlap with Rounds 1-2!),
  2. Paired Classical (zero-residual) vs. Trained Residual RL (`rl_draw_v6/best.pt`) benchmarking!
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from g1_draw.control.wbc_balance import G1DrawWBCController, default_wbc_ckpt_path
from g1_draw.corpus.fonts import text_to_strokes
from g1_draw.corpus.ui_widgets import DrawingTask, _arrow, _checkbox, _rounded_rect
from g1_draw.rl.drawing_env_v4 import DrawV4Config, G1ZeroDotDrawEnv
from g1_draw.sim.configs import SurfaceConfig, TOOLS, ToolConfig, revo2_grasp_profile, select_grasp_for_diameter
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


def build_novel_circuit(w: float, h: float) -> DrawingTask:
    w_eff, h_eff = 0.80 * w, 0.76 * h
    u0, u1 = -0.5 * w_eff, 0.5 * w_eff
    v0, v1 = -0.5 * h_eff, 0.5 * h_eff
    strokes: List[np.ndarray] = []
    th = min(0.16 * h_eff, 0.025)
    s_hdr, _ = text_to_strokes("SIGNAL", u0 + 0.24 * w_eff, v1 - 1.05 * th, th, style="sans")
    strokes.extend(s_hdr)
    # Center block: IN -> [AMP] -> OUT (balanced symmetric arrow lengths!)
    by0, by1 = v0 + 0.24 * h_eff, v0 + 0.62 * h_eff
    ym = 0.5 * (by0 + by1)
    bx0, bx1 = -0.19 * w_eff, 0.11 * w_eff
    strokes.append(_rounded_rect(bx0, by0, bx1, by1, r=0.007))
    lh = min(0.15 * h_eff, 0.024)
    s_in, _ = text_to_strokes("IN", u0 + 0.01 * w_eff, ym - 0.5 * lh, lh, style="sans")
    s_amp, _ = text_to_strokes("AMP", bx0 + 0.055 * w_eff, ym - 0.5 * lh, lh, style="sans")
    s_out, _ = text_to_strokes("OUT", u1 - 0.20 * w_eff, ym - 0.5 * lh, lh, style="sans")
    strokes.extend(s_in + s_amp + s_out)
    strokes.extend(_arrow((u0 + 0.15 * w_eff, ym), (bx0 - 0.02 * w_eff, ym), head=0.0085))
    strokes.extend(_arrow((bx1 + 0.02 * w_eff, ym), (u1 - 0.22 * w_eff, ym), head=0.0085))
    return DrawingTask(name="novel_circuit", category="novel_diagram", strokes_uv_m=strokes, meta={"gt": "SIGNAL | IN -> [AMP] -> OUT"})


def build_novel_schedule(w: float, h: float) -> DrawingTask:
    w_eff, h_eff = 0.80 * w, 0.78 * h
    u0, u1 = -0.5 * w_eff, 0.5 * w_eff
    v0, v1 = -0.5 * h_eff, 0.5 * h_eff
    col_x = u0 + 0.44 * w_eff
    row_ys = [v1, v1 - 0.34 * h_eff, v1 - 0.67 * h_eff, v0]
    strokes: List[np.ndarray] = [
        _rounded_rect(u0, v0, u1, v1, r=0.006),
        np.array([[col_x, v0], [col_x, v1]], dtype=np.float64),
        np.array([[u0, row_ys[1]], [u1, row_ys[1]]], dtype=np.float64),
        np.array([[u0, row_ys[2]], [u1, row_ys[2]]], dtype=np.float64),
    ]
    rows = [("DAY", "TASK"), ("MON", "RUN"), ("TUE", "LAB")]
    th = min(0.54 * 0.33 * h_eff, 0.022)
    for i, (c0, c1) in enumerate(rows):
        yc = 0.5 * (row_ys[i] + row_ys[i + 1]) - 0.5 * th
        sl, _ = text_to_strokes(c0, u0 + 0.06 * w_eff, yc, th, style="sans")
        sr, _ = text_to_strokes(c1, col_x + 0.07 * w_eff, yc, th, style="sans")
        strokes.extend(sl + sr)
    return DrawingTask(name="novel_schedule", category="novel_table", strokes_uv_m=strokes, meta={"gt": "Table: DAY|TASK, MON|RUN, TUE|LAB"})


def build_novel_linegraph(w: float, h: float) -> DrawingTask:
    w_eff, h_eff = 0.80 * w, 0.78 * h
    u0, u1 = -0.5 * w_eff, 0.5 * w_eff
    v0, v1 = -0.5 * h_eff, 0.5 * h_eff
    strokes: List[np.ndarray] = []
    th = min(0.16 * h_eff, 0.023)
    st, _ = text_to_strokes("SPEED", u0 + 0.06 * w_eff, v1 - 1.05 * th, th, style="sans")
    strokes.extend(st)
    ax0, ax1 = u0 + 0.12 * w_eff, u1 - 0.06 * w_eff
    ay0, ay1 = v0 + 0.22 * h_eff, v1 - 1.45 * th
    strokes.append(np.array([[ax0, ay1], [ax0, ay0], [ax1, ay0]], dtype=np.float64))
    xs = [ax0 + 0.12 * (ax1 - ax0), ax0 + 0.50 * (ax1 - ax0), ax0 + 0.88 * (ax1 - ax0)]
    ys = [ay0 + 0.24 * (ay1 - ay0), ay0 + 0.58 * (ay1 - ay0), ay0 + 0.90 * (ay1 - ay0)]
    strokes.append(np.array(list(zip(xs, ys)), dtype=np.float64))
    lh = min(0.13 * h_eff, 0.019)
    for px, lbl in zip(xs, ("A", "B", "C")):
        sl, _ = text_to_strokes(lbl, px - 0.35 * lh, v0 + 0.03 * h_eff, lh, style="sans")
        strokes.extend(sl)
    return DrawingTask(name="novel_linegraph", category="novel_chart", strokes_uv_m=strokes, meta={"gt": "Line chart: SPEED | rising line over A B C"})


def build_novel_geometry(w: float, h: float) -> DrawingTask:
    w_eff, h_eff = 0.80 * w, 0.78 * h
    u0, u1 = -0.5 * w_eff, 0.5 * w_eff
    v0, v1 = -0.5 * h_eff, 0.5 * h_eff
    strokes: List[np.ndarray] = []
    th = min(0.16 * h_eff, 0.025)
    s1, _ = text_to_strokes("MATH 101", u0 + 0.05 * w_eff, v1 - 1.08 * th, th, style="sans")
    strokes.extend(s1)
    s2, _ = text_to_strokes("A + B = C", u0 + 0.02 * w_eff, v0 + 0.14 * h_eff, 0.80 * th, style="sans")
    strokes.extend(s2)
    # Clean right triangle on right half with right-angle square
    tx0, tx1 = u0 + 0.62 * w_eff, u1 - 0.04 * w_eff
    ty0, ty1 = v0 + 0.14 * h_eff, v0 + 0.60 * h_eff
    strokes.append(np.array([[tx0, ty0], [tx1, ty0], [tx0, ty1], [tx0, ty0]], dtype=np.float64))
    sq = 0.07 * h_eff
    strokes.append(np.array([[tx0, ty0 + sq], [tx0 + sq, ty0 + sq], [tx0 + sq, ty0]], dtype=np.float64))
    return DrawingTask(name="novel_geometry", category="novel_math", strokes_uv_m=strokes, meta={"gt": "MATH 101 | A + B = C | right triangle"})


def build_novel_menu(w: float, h: float) -> DrawingTask:
    w_eff, h_eff = 0.80 * w, 0.78 * h
    u0, u1 = -0.5 * w_eff, 0.5 * w_eff
    v0, v1 = -0.5 * h_eff, 0.5 * h_eff
    strokes: List[np.ndarray] = []
    th = min(0.16 * h_eff, 0.026)
    s1, _ = text_to_strokes("MENU", u0 + 0.06 * w_eff, v1 - 1.05 * th, th, style="sans")
    strokes.extend(s1)
    cb = min(0.17 * h_eff, 0.026)
    for i, lbl in enumerate(("WALK", "WAVE", "DRAW")):
        vy = v0 + (0.52 - i * 0.25) * h_eff
        strokes.append(_checkbox(u0 + 0.07 * w_eff, vy, cb))
        ls, _ = text_to_strokes(lbl, u0 + 0.11 * w_eff + cb, vy + 0.06 * cb, cb * 0.86, style="sans")
        strokes.extend(ls)
    return DrawingTask(name="novel_menu", category="novel_checklist", strokes_uv_m=strokes, meta={"gt": "MENU | [ ] WALK | [ ] WAVE | [ ] DRAW"})


def build_novel_star(w: float, h: float) -> DrawingTask:
    w_eff, h_eff = 0.80 * w, 0.78 * h
    u0, u1 = -0.5 * w_eff, 0.5 * w_eff
    v0, v1 = -0.5 * h_eff, 0.5 * h_eff
    strokes: List[np.ndarray] = []
    th = min(0.17 * h_eff, 0.024)
    st, _ = text_to_strokes("STAR G1", u0 + 0.08 * w_eff, v1 - 1.08 * th, th, style="sans")
    strokes.extend(st)
    # 5-point star (left)
    cx1, cy1 = u0 + 0.28 * w_eff, v0 + 0.36 * h_eff
    r_out, r_in = min(0.20 * w_eff, 0.26 * h_eff), min(0.085 * w_eff, 0.11 * h_eff)
    pts = []
    for k in range(11):
        ang = np.pi / 2.0 + k * np.pi / 5.0
        rr = r_out if (k % 2 == 0) else r_in
        pts.append([cx1 + rr * np.cos(ang), cy1 + rr * np.sin(ang)])
    strokes.append(np.array(pts, dtype=np.float64))
    # Smiley face (right)
    cx2, cy2 = u0 + 0.74 * w_eff, v0 + 0.36 * h_eff
    rf = min(0.18 * w_eff, 0.24 * h_eff)
    ang = np.linspace(0.0, 2.0 * np.pi, 28)
    strokes.append(np.column_stack([cx2 + rf * np.cos(ang), cy2 + rf * np.sin(ang)]))
    # 2 small eye circles + smile arc
    for sx in (-0.34, 0.34):
        ea = np.linspace(0.0, 2.0 * np.pi, 14)
        strokes.append(np.column_stack([cx2 + sx * rf + 0.11 * rf * np.cos(ea), cy2 + 0.24 * rf + 0.11 * rf * np.sin(ea)]))
    sa = np.linspace(np.radians(210), np.radians(330), 14)
    strokes.append(np.column_stack([cx2 + 0.52 * rf * np.cos(sa), cy2 - 0.06 * rf + 0.44 * rf * np.sin(sa)]))
    return DrawingTask(name="novel_star", category="novel_sketch", strokes_uv_m=strokes, meta={"gt": "STAR G1 + 5-point star + smiley face"})


def get_novel_scenarios() -> List[Dict[str, Any]]:
    return [
        dict(
            idx=1, name="novel_01_circuit_wall104",
            surface=SurfaceConfig(kind="whiteboard", width=0.38, height=0.25, center=(0.41, -0.05, 1.04), tilt_from_vertical_rad=0.04, yaw_rad=0.09),
            tool=_make_tool("dry_erase", 12.6),
            task=build_novel_circuit(0.38, 0.25),
            gt="SIGNAL | IN -> [AMP] -> OUT",
        ),
        dict(
            idx=2, name="novel_02_schedule_desk60",
            surface=SurfaceConfig(kind="flat_whiteboard", width=0.28, height=0.19, center=(0.34, -0.05, 0.60), tilt_from_vertical_rad=1.50, yaw_rad=-0.06),
            tool=_make_tool("dry_erase", 19.0),
            task=build_novel_schedule(0.28, 0.19),
            gt="Table: DAY|TASK, MON|RUN, TUE|LAB",
        ),
        dict(
            idx=3, name="novel_03_graph_paper74",
            surface=SurfaceConfig(kind="paper_desk", width=0.26, height=0.19, center=(0.35, -0.05, 0.74), tilt_from_vertical_rad=1.55, yaw_rad=0.05, desk_friction_mu=0.18),
            tool=_make_tool("pencil", 7.4),
            task=build_novel_linegraph(0.26, 0.19),
            gt="Line chart: SPEED | rising line over A B C",
        ),
        dict(
            idx=4, name="novel_04_math_easel88",
            surface=SurfaceConfig(kind="whiteboard", width=0.34, height=0.23, center=(0.39, -0.05, 0.88), tilt_from_vertical_rad=0.40, yaw_rad=-0.07),
            tool=_make_tool("pen", 9.2),
            task=build_novel_geometry(0.34, 0.23),
            gt="MATH 101 | A + B = C | right triangle",
        ),
        dict(
            idx=5, name="novel_05_menu_wall96",
            surface=SurfaceConfig(kind="whiteboard", width=0.34, height=0.23, center=(0.40, -0.05, 0.96), tilt_from_vertical_rad=0.10, yaw_rad=-0.11),
            tool=_make_tool("dry_erase", 15.5),
            task=build_novel_menu(0.34, 0.23),
            gt="MENU | [ ] WALK | [ ] WAVE | [ ] DRAW",
        ),
        dict(
            idx=6, name="novel_06_star_paper70",
            surface=SurfaceConfig(kind="paper_desk", width=0.26, height=0.19, center=(0.35, -0.05, 0.70), tilt_from_vertical_rad=1.55, yaw_rad=-0.04, desk_friction_mu=0.17),
            tool=_make_tool("pencil", 8.0),
            task=build_novel_star(0.26, 0.19),
            gt="STAR G1 + 5-point star + smiley face",
        ),
    ]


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
    seed = int(job["seed"]) + int(sc["idx"]) * 29

    wbc = G1DrawWBCController(ckpt_path=Path(wbc_ckpt) if wbc_ckpt else None, device="cpu")
    cfg = DrawV4Config(fix_pelvis_base=False, wbc_ckpt_path=wbc_ckpt, domain_randomize=use_dr, visual_servo_prob=1.0, max_steps=11000)
    env = G1ZeroDotDrawEnv(cfg=cfg, seed=seed, wbc_controller=wbc)

    policy, obs_rms = None, None
    if ckpt_path and ckpt_path != "none" and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        policy = DrawActorCritic(int(ck.get("obs_dim", env.obs_dim)), int(ck.get("act_dim", env.act_dim)), hidden=int(ck.get("hidden", 256)))
        policy.load_state_dict(ck["policy"] if "policy" in ck else ck["model"])
        policy.eval()
        obs_rms = RunningMeanStd(int(ck.get("obs_dim", env.obs_dim)))
        obs_rms.load_state_dict(ck["obs_rms"])

    obs, _ = env.reset(seed=seed, surface=sc["surface"], tool=sc["tool"], task=sc["task"])
    done = False
    info: Dict[str, Any] = {}
    paper_drift_mm = 0.0
    steps = 0
    while not done:
        if policy is not None and obs_rms is not None:
            with torch.no_grad():
                act = policy.act_deterministic(torch.from_numpy(obs_rms.normalize(obs)).unsqueeze(0)).squeeze(0).numpy()
        else:
            act = np.zeros(env.act_dim, dtype=np.float32)
        obs, _r, term, trunc, info = env.step(act)
        steps += 1
        paper_drift_mm = max(paper_drift_mm, float(info.get("paper_drift_mm", 0.0)))
        done = bool(term or trunc)

    m = env.sim.canvas.compute_metrics()
    blind_dir = out_dir / "blind"
    comp_dir = out_dir / "compare"
    blind_dir.mkdir(parents=True, exist_ok=True)
    comp_dir.mkdir(parents=True, exist_ok=True)
    bpath = blind_dir / f"novel_blind_{sc['idx']:02d}.png"
    cpath = comp_dir / f"{sc['idx']:02d}_{sc['name']}_compare.png"
    cv2.imwrite(str(bpath), cv2.cvtColor(env.sim.canvas.rgb, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(cpath), cv2.cvtColor(env.sim.canvas.make_comparison_image(), cv2.COLOR_RGB2BGR))

    row = {
        "idx": sc["idx"], "name": sc["name"], "gt": sc["gt"],
        "tool_kind": sc["tool"].kind, "tool_diam_mm": sc["tool"].diameter_mm, "grasp_style": sc["tool"].grasp_style,
        "chamfer_mm": round(float(m.chamfer_mm), 3),
        "recall_1_5mm": round(float(m.target_recall_1_5mm), 4),
        "precision_1_5mm": round(float(m.ink_precision_1_5mm), 4),
        "continuity": round(float(m.stroke_continuity), 4),
        "smudge_ratio": round(float(m.smudge_ratio), 4),
        "paper_drift_mm": round(float(paper_drift_mm), 2),
        "foot_mm": round(float(info.get("max_foot_move_mm", 0.0)), 1),
        "e_grasp_rms_mm": round(float(info.get("e_grasp_rms_mm", 0.0)), 2),
        "e_track_rms_mm": round(float(info.get("e_track_rms_mm", 0.0)), 2),
        "finished": bool(info.get("finished", 0.0) > 0.5),
        "fallen": bool(env.sim.is_fallen()),
        "steps": steps, "wall_s": round(time.time() - t0, 1),
        "blind_png": str(bpath), "compare_png": str(cpath),
    }
    env.close()
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="none")
    ap.add_argument("--wbc-ckpt", default=str(default_wbc_ckpt_path() or ""))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=3030)
    ap.add_argument("--dr", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scens = get_novel_scenarios()
    jobs = [{"scenario": sc, "ckpt": args.ckpt, "wbc_ckpt": args.wbc_ckpt, "out_dir": str(out_dir), "dr": args.dr, "seed": args.seed} for sc in scens]
    t0 = time.time()
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as ex:
        rows = sorted(list(ex.map(_run_one, jobs)), key=lambda r: r["idx"])

    print(f"\n=== NOVEL UNSEEN EVAL (ckpt={args.ckpt}, dr={args.dr}, total={time.time()-t0:.1f}s) ===", flush=True)
    for r in rows:
        print(
            f"[N{r['idx']:02d}] {r['name']:24s} ({r['grasp_style']:16s}) "
            f"chamf={r['chamfer_mm']:4.2f}mm rec1.5={r['recall_1_5mm']*100:5.1f}% prec1.5={r['precision_1_5mm']*100:5.1f}% "
            f"cont={r['continuity']*100:5.1f}% smg={r['smudge_ratio']*100:4.1f}% grsp={r['e_grasp_rms_mm']:4.1f} trk={r['e_track_rms_mm']:3.1f} "
            f"pdr={r['paper_drift_mm']:3.1f}mm foot={r['foot_mm']:4.1f}mm fin={int(r['finished'])} fell={r['fallen']}",
            flush=True,
        )
    summary = {
        "ckpt": args.ckpt, "dr": args.dr, "n_fallen": sum(int(r["fallen"]) for r in rows),
        "n_finished": sum(int(r["finished"]) for r in rows),
        "mean_chamfer_mm": round(float(np.mean([r["chamfer_mm"] for r in rows])), 3),
        "mean_recall_1_5mm": round(float(np.mean([r["recall_1_5mm"] for r in rows])), 4),
        "mean_precision_1_5mm": round(float(np.mean([r["precision_1_5mm"] for r in rows])), 4),
        "mean_continuity": round(float(np.mean([r["continuity"] for r in rows])), 4),
        "mean_smudge": round(float(np.mean([r["smudge_ratio"] for r in rows])), 4),
        "max_foot_mm": round(float(max(r["foot_mm"] for r in rows)), 1),
        "results": rows,
    }
    print(f"NOVEL SUMMARY: fell={summary['n_fallen']}/{len(rows)} fin={summary['n_finished']}/{len(rows)} mean_chamf={summary['mean_chamfer_mm']:.2f}mm mean_rec1.5={summary['mean_recall_1_5mm']*100:.1f}% max_foot={summary['max_foot_mm']:.1f}mm", flush=True)
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
