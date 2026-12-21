"""End-to-end physical MuJoCo demo suite for Unitree G1 EDU U8 + BrainCo Revo 2.

Tests & renders:
  1. Whiteboard + Dry-Erase Marker: Draw interactive OpenUI Card -> Left-hand Erase -> Draw BarChart
  2. Paper Desk + Gel Pen: Draw Flowchart on Sheet 1 -> Left-hand Sheet Swap -> Draw Rocket SVG on Sheet 2
  3. Slanted Easel + Graphite Pencil (under +5mm RGB depth error): Draw Multi-Font Serif/Italic Text
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional
import imageio.v2 as imageio
import numpy as np
import torch

from g1_draw.control import erase_whiteboard_region, replace_paper_sheet
from g1_draw.corpus import (
    DrawingTask,
    build_openui_barchart_task,
    build_openui_card_task,
    build_openui_flowchart_task,
    fit_strokes_to_box,
    parse_svg_xml,
    BUILTIN_SVGS,
    text_to_strokes,
)
from g1_draw.rl import G1PrecisionDrawEnv, RLConfig, load_checkpoint
from g1_draw.sim import TOOLS, make_surface_preset


def _run_task_on_env(
    env: G1PrecisionDrawEnv,
    policy_bundle=None,
    record_frames: Optional[List[np.ndarray]] = None,
    frame_stride: int = 4,
    camera: str = "observer_cam",
) -> dict:
    obs = env._get_obs()
    step_i = 0
    info = {}
    while True:
        if policy_bundle is None:
            action = np.zeros(env.act_dim, dtype=np.float32)
        else:
            policy, obs_rms, device = policy_bundle
            n_obs = obs_rms.normalize(obs)
            action = policy.act_deterministic(torch.as_tensor(n_obs, device=device).unsqueeze(0)).squeeze(0).cpu().numpy()

        obs, rew, term, trunc, info = env.step(action)
        if record_frames is not None and (step_i % frame_stride == 0):
            record_frames.append(env.sim.render(camera, 480, 360))
        step_i += 1
        if term or trunc:
            break
    if record_frames is not None:
        record_frames.append(env.sim.render(camera, 480, 360))
    return info


def run_whiteboard_demo(out_dir: Path, policy_bundle=None, save_gif: bool = False) -> None:
    print("\n=== DEMO 1: WHITEBOARD + DRY-ERASE MARKER (Draw OpenUI Card -> Left-Hand Erase -> Draw BarChart) ===", flush=True)
    surf = make_surface_preset("whiteboard", width=0.40, height=0.30)
    tool = TOOLS["dry_erase"]
    card_task = build_openui_card_task(
        surf.width, surf.height,
        title="OPENUI G1",
        subtitle="PICK ONE:",
        buttons=[("CHART", "Show bar chart"), ("SKETCH", "Draw robot")],
        sketch_name="robot",
        font_style="sans",
    )

    cfg = RLConfig(domain_randomize=False, canvas_res=(512, 384))
    env = G1PrecisionDrawEnv(cfg=cfg, fixed_surface=surf, fixed_tool=tool, fixed_task=card_task)
    env.reset(surface=surf, tool=tool, task=card_task, full_task=True)

    frames: Optional[List[np.ndarray]] = [] if save_gif else None
    info1 = _run_task_on_env(env, policy_bundle=policy_bundle, record_frames=frames, frame_stride=10, camera="observer_cam")
    m1 = info1["metrics"]
    slip1, _, _ = env.sim.get_tool_in_hand_state()
    print(
        f"  [Card Drawn] Chamfer={m1.chamfer_mm:.2f}mm | Recall@3mm={m1.target_recall_3mm*100:.1f}% | "
        f"Prec@3mm={m1.ink_precision_3mm*100:.1f}% | IoU={m1.iou:.2f} | Smudge={m1.smudge_ratio*100:.1f}% | "
        f"ForceOK={m1.force_in_band_ratio*100:.1f}% | R_slip={slip1*1000:.1f}mm",
        flush=True,
    )
    imageio.imwrite(out_dir / "whiteboard_card_3d.png", env.sim.render("observer_cam", 640, 480))
    imageio.imwrite(out_dir / "whiteboard_card_hand.png", env.sim.render("hand_cam", 640, 480))
    imageio.imwrite(out_dir / "whiteboard_card_compare.png", env.sim.canvas.make_comparison_image())

    er_step = [0]
    def _on_erase():
        if frames is not None and er_step[0] % 6 == 0:
            frames.append(env.sim.render("observer_cam", 480, 360))
        er_step[0] += 1

    rem_frac = erase_whiteboard_region(env.sim, env.ik, on_step=_on_erase)
    print(f"  [Left-Hand Erase] Ink remaining after wipe: {rem_frac*100:.1f}%", flush=True)
    imageio.imwrite(out_dir / "whiteboard_after_erase_3d.png", env.sim.render("observer_cam", 640, 480))

    env.sim.canvas.clear()
    chart_task = build_openui_barchart_task(
        surf.width, surf.height, title="G1 SCORE", labels=("Q1", "Q2", "Q3", "Q4"), values=(0.45, 0.72, 0.88, 0.96)
    )
    env.task = chart_task
    from g1_draw.corpus import plan_drawing_waypoints
    env.waypoints = plan_drawing_waypoints(
        chart_task.strokes_uv_m, step_m=0.0028, pen_up_z_m=0.030, touch_down_steps=6, lift_off_steps=6
    )
    env.sim.canvas.render_target_strokes(chart_task.strokes_uv_m, ink_width_mm=tool.ink_width_mm)
    env.admittance.reset()
    env._wp_cursor = 0.0
    env._step_count = 0
    env._move_to_start_waypoint()
    info2 = _run_task_on_env(env, policy_bundle=policy_bundle, record_frames=frames, frame_stride=10, camera="observer_cam")
    m2 = info2["metrics"]
    print(
        f"  [BarChart Drawn] Chamfer={m2.chamfer_mm:.2f}mm | Recall@3mm={m2.target_recall_3mm*100:.1f}% | "
        f"IoU={m2.iou:.2f} | Smudge={m2.smudge_ratio*100:.1f}%",
        flush=True,
    )
    imageio.imwrite(out_dir / "whiteboard_chart_compare.png", env.sim.canvas.make_comparison_image())
    imageio.imwrite(out_dir / "whiteboard_chart_3d.png", env.sim.render("observer_cam", 640, 480))
    if frames:
        imageio.mimsave(out_dir / "whiteboard_demo.gif", frames[::2], fps=12)
    env.close()


def run_paper_desk_demo(out_dir: Path, policy_bundle=None, save_gif: bool = False) -> None:
    print("\n=== DEMO 2: PAPER DESK + GEL PEN (Draw Flowchart on Sheet 1 -> Left-Hand Paper Swap -> Draw Rocket on Sheet 2) ===", flush=True)
    surf = make_surface_preset("paper_desk", width=0.28, height=0.216)
    tool = TOOLS["pen"]
    flow_task = build_openui_flowchart_task(surf.width, surf.height, nodes=("ASK", "UI", "G1"), font_style="sans")

    cfg = RLConfig(domain_randomize=False, canvas_res=(512, 384))
    env = G1PrecisionDrawEnv(cfg=cfg, fixed_surface=surf, fixed_tool=tool, fixed_task=flow_task)
    env.reset(surface=surf, tool=tool, task=flow_task, full_task=True)

    frames: Optional[List[np.ndarray]] = [] if save_gif else None
    info1 = _run_task_on_env(env, policy_bundle=policy_bundle, record_frames=frames, frame_stride=8, camera="observer_cam")
    m1 = info1["metrics"]
    print(
        f"  [Sheet 1 Flowchart] Chamfer={m1.chamfer_mm:.2f}mm | Recall@3mm={m1.target_recall_3mm*100:.1f}% | "
        f"IoU={m1.iou:.2f} | Smudge={m1.smudge_ratio*100:.1f}%",
        flush=True,
    )
    imageio.imwrite(out_dir / "paper_sheet1_3d.png", env.sim.render("observer_cam", 640, 480))
    imageio.imwrite(out_dir / "paper_sheet1_compare.png", env.sim.canvas.make_comparison_image())

    sw_step = [0]
    def _on_swap():
        if frames is not None and sw_step[0] % 3 == 0:
            frames.append(env.sim.render("observer_cam", 480, 360))
        sw_step[0] += 1

    swapped = replace_paper_sheet(env.sim, env.ik, on_step=_on_swap)
    print(f"  [Left-Hand Paper Swap] Swapped={swapped} | Active sheet index={env.sim.active_sheet_idx}", flush=True)
    imageio.imwrite(out_dir / "paper_after_swap_3d.png", env.sim.render("observer_cam", 640, 480))

    raw_rocket = parse_svg_xml(BUILTIN_SVGS["rocket"])
    fitted = fit_strokes_to_box(raw_rocket, -0.36 * surf.width, -0.36 * surf.height, 0.36 * surf.width, 0.36 * surf.height)
    rocket_task = DrawingTask("svg_rocket", "svg", fitted)
    from g1_draw.corpus import plan_drawing_waypoints
    env.task = rocket_task
    env.waypoints = plan_drawing_waypoints(
        rocket_task.strokes_uv_m, step_m=0.0028, pen_up_z_m=0.030, touch_down_steps=6, lift_off_steps=6
    )
    env.sim.canvas.render_target_strokes(rocket_task.strokes_uv_m, ink_width_mm=tool.ink_width_mm)
    env.admittance.reset()
    env._wp_cursor = 0.0
    env._step_count = 0
    env._move_to_start_waypoint()
    info2 = _run_task_on_env(env, policy_bundle=policy_bundle, record_frames=frames, frame_stride=8, camera="observer_cam")
    m2 = info2["metrics"]
    print(
        f"  [Sheet 2 Rocket SVG] Chamfer={m2.chamfer_mm:.2f}mm | Recall@3mm={m2.target_recall_3mm*100:.1f}% | "
        f"IoU={m2.iou:.2f} | Smudge={m2.smudge_ratio*100:.1f}%",
        flush=True,
    )
    imageio.imwrite(out_dir / "paper_sheet2_3d.png", env.sim.render("observer_cam", 640, 480))
    imageio.imwrite(out_dir / "paper_sheet2_compare.png", env.sim.canvas.make_comparison_image())
    if frames:
        imageio.mimsave(out_dir / "paper_swap_demo.gif", frames[::2], fps=12)
    env.close()


def run_easel_pencil_demo(out_dir: Path, policy_bundle=None) -> None:
    print("\n=== DEMO 3: SLANTED EASEL + GRAPHITE PENCIL (Italic Text under 4mm Calibration Offset) ===", flush=True)
    surf = make_surface_preset("easel", width=0.36, height=0.26)
    tool = TOOLS["pencil"]
    raw_txt, _ = text_to_strokes("BURN\nTHE CHAT!", 0.0, 0.0, 0.05, style="italic")
    fitted = fit_strokes_to_box(raw_txt, -0.38 * surf.width, -0.35 * surf.height, 0.38 * surf.width, 0.35 * surf.height)
    txt_task = DrawingTask("italic_text", "font", fitted)

    cfg = RLConfig(domain_randomize=False, canvas_res=(512, 384))
    env = G1PrecisionDrawEnv(cfg=cfg, fixed_surface=surf, fixed_tool=tool, fixed_task=txt_task)
    env.reset(surface=surf, tool=tool, task=txt_task, full_task=True)
    env.sim.calib_offset_m = np.array([0.004, 0.0, 0.002], dtype=np.float64)
    info = _run_task_on_env(env, policy_bundle=policy_bundle)
    m = info["metrics"]
    print(
        f"  [Easel Pencil] Chamfer={m.chamfer_mm:.2f}mm | Recall@3mm={m.target_recall_3mm*100:.1f}% | "
        f"IoU={m.iou:.2f} | Smudge={m.smudge_ratio*100:.1f}% | ForceOK={m.force_in_band_ratio*100:.1f}%",
        flush=True,
    )
    imageio.imwrite(out_dir / "easel_pencil_3d.png", env.sim.render("observer_cam", 640, 480))
    imageio.imwrite(out_dir / "easel_pencil_compare.png", env.sim.canvas.make_comparison_image())
    env.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/demo_suite"))
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--save-gif", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    bundle = None
    if args.checkpoint is not None and args.checkpoint.exists():
        pol, rms, _ = load_checkpoint(args.checkpoint, device=args.device)
        bundle = (pol, rms, torch.device(args.device))
        print(f"Loaded RL policy checkpoint: {args.checkpoint}", flush=True)

    run_whiteboard_demo(args.out_dir, policy_bundle=bundle, save_gif=args.save_gif)
    run_paper_desk_demo(args.out_dir, policy_bundle=bundle, save_gif=args.save_gif)
    run_easel_pencil_demo(args.out_dir, policy_bundle=bundle)
    print(f"\nSaved all renders & comparisons to: {args.out_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
