"""Record final Sim2Real showcase, ablation, and bi-manual workflow H.264 MP4s using outputs/rl_sim2real/best.pt."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from typing import Dict, List, Optional, Tuple
import cv2
import imageio.v2 as imageio
import numpy as np
import torch

from g1_draw.control.ik_controller import G1WholeBodyIK
from g1_draw.control.surface_actions import erase_whiteboard_region, replace_paper_sheet
from g1_draw.corpus import (
    DrawingTask,
    build_fine_arrows_and_text_task,
    build_openui_card_task,
    build_openui_flowchart_task,
    fit_strokes_to_box,
    text_to_strokes,
)
from g1_draw.rl.drawing_env import G1PrecisionDrawEnv, RLConfig
from g1_draw.rl.ppo_trainer import ResidualActorCritic, RunningMeanStd, load_checkpoint
from g1_draw.rl.video_recorder import (
    _compose_hud_frame,
    _compose_summary_card,
    record_policy_episode_mp4,
    stitch_progression_reel,
)
from g1_draw.sim.configs import SurfaceConfig, TOOLS, make_surface_preset


def _make_title_card(title: str, subtitle: str, w: int = 960, h: int = 440, fps: int = 20, secs: float = 1.4) -> List[np.ndarray]:
    frame = np.full((h, w, 3), 18, dtype=np.uint8)
    cv2.rectangle(frame, (36, 36), (w - 36, h - 36), (85, 220, 255), 2)
    cv2.putText(frame, title, (64, h // 2 - 14), cv2.FONT_HERSHEY_SIMPLEX, 1.05, (85, 220, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, subtitle, (64, h // 2 + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (230, 235, 242), 1, cv2.LINE_AA)
    return [frame] * int(round(fps * secs))


def _write_mp4(frames: List[np.ndarray], out_mp4: Path, fps: int = 20) -> None:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    w = imageio.get_writer(
        str(out_mp4),
        fps=fps,
        codec="libx264",
        quality=7,
        pixelformat="yuv420p",
        macro_block_size=1,
    )
    for fr in frames:
        w.append_data(fr)
    w.close()


def _rollout_frames(
    env: G1PrecisionDrawEnv,
    policy: ResidualActorCritic,
    obs_rms: RunningMeanStd,
    stage_label: str,
    device: str = "cpu",
    frame_stride: int = 9,
    max_steps: int = 4500,
) -> Tuple[List[np.ndarray], Dict[str, float]]:
    frames: List[np.ndarray] = []
    obs = env._get_obs()
    max_slip = 0.0
    max_drift = 0.0
    dropped = False
    info: Dict = {}
    for st in range(max_steps):
        n_obs = obs_rms.normalize(obs)
        act = policy.act_deterministic(torch.as_tensor(n_obs, device=device).unsqueeze(0)).squeeze(0).cpu().numpy()
        obs, _, term, trunc, info = env.step(act)
        max_slip = max(max_slip, float(info.get("slip_mm", 0.0)))
        max_drift = max(max_drift, float(info.get("paper_drift_mm", 0.0)))
        dropped = dropped or bool(info.get("dropped", False))
        if st % frame_stride == 0 or term or trunc or st == max_steps - 1:
            assert env.sim is not None
            v3d = env.sim.render("observer_cam", 480, 360)
            pip = env.sim.render_hand_closeup(176, 132)
            frames.append(_compose_hud_frame(v3d, env, stage_label, info, st, hand_pip=pip))
        if term or trunc:
            break
    assert env.sim is not None
    m = env.sim.canvas.compute_metrics()
    if frames:
        card = _compose_summary_card(frames[-1], stage_label, m, max_slip, dropped)
        frames.extend([card] * 26)
    return frames, {
        "chamfer_mm": float(m.chamfer_mm),
        "recall_3mm": float(m.target_recall_3mm),
        "iou": float(m.iou),
        "smudge_ratio": float(m.smudge_ratio),
        "max_slip_mm": float(max_slip),
        "max_paper_drift_mm": float(max_drift),
        "dropped": float(dropped),
    }


def record_loose_paper_ablation(out_mp4: Path, policy: ResidualActorCritic, obs_rms: RunningMeanStd, device: str) -> Dict:
    """Record dramatic ablation: unpinned loose paper sliding 400mm vs. left Revo 2 pinning at ~0mm drift."""
    pp = make_surface_preset("paper_desk", width=0.28, height=0.216)
    task = build_openui_flowchart_task(pp.width, pp.height, ("ASK", "UI", "G1"), font_style="sans")

    tmp_unpinned = out_mp4.parent / "_tmp_unpinned.mp4"
    tmp_pinned = out_mp4.parent / "_tmp_pinned.mp4"

    r_unp = record_policy_episode_mp4(
        tmp_unpinned, pp, TOOLS["pen"], task,
        stage_label="ABLATION A: UNPINNED PAPER",
        policy=policy, obs_rms=obs_rms, device=device,
        calib_offset_m=(0.0, 0.0, 0.0015), sway_amp_m=0.002,
        frame_stride=9, fps=20, max_steps=4400, enable_left_paper_pinning=False,
    )
    r_pin = record_policy_episode_mp4(
        tmp_pinned, pp, TOOLS["pen"], task,
        stage_label="ABLATION B: LEFT REVO 2 PIN",
        policy=policy, obs_rms=obs_rms, device=device,
        calib_offset_m=(0.0, 0.0, 0.002), sway_amp_m=0.002,
        frame_stride=9, fps=20, max_steps=4400, enable_left_paper_pinning=True,
    )

    frames: List[np.ndarray] = []
    frames.extend(_make_title_card("LOOSE PAPER ABLATION: PART 1 (UNPINNED)", "Loose sheet on desk (mu=0.22) WITHOUT left hand -> paper slides & twists!"))
    for fr in imageio.get_reader(str(tmp_unpinned)):
        frames.append(fr)
    frames.extend(_make_title_card("LOOSE PAPER ABLATION: PART 2 (LEFT REVO 2 PIN)", "Left BrainCo Revo 2 pins corner (~11N) -> rock-solid calligraphy!"))
    for fr in imageio.get_reader(str(tmp_pinned)):
        frames.append(fr)
    _write_mp4(frames, out_mp4, fps=20)
    tmp_unpinned.unlink(missing_ok=True)
    tmp_pinned.unlink(missing_ok=True)
    return {"unpinned": r_unp, "pinned": r_pin}


def record_randomized_surfaces_reel(out_mp4: Path, policy: ResidualActorCritic, obs_rms: RunningMeanStd, device: str) -> Dict:
    """Single policy generalizing across randomized table heights (69cm/84cm), yawed loose paper, angled 46x32cm board & easel."""
    low_desk = SurfaceConfig("paper_desk", 0.28, 0.216, (0.37, -0.09, 0.69), np.pi / 2.0, yaw_rad=-0.20, desk_friction_mu=0.22, border_width=0.012, surface_rgb=(252, 251, 246))
    tall_desk = SurfaceConfig("paper_desk", 0.26, 0.20, (0.38, -0.07, 0.84), np.pi / 2.0, yaw_rad=0.20, desk_friction_mu=0.22, border_width=0.012, surface_rgb=(252, 251, 246))
    angled_wb = SurfaceConfig("whiteboard", 0.46, 0.32, (0.45, -0.10, 1.02), 0.16, yaw_rad=0.22, surface_rgb=(248, 250, 252))
    easel = make_surface_preset("easel", width=0.34, height=0.25)

    raw_wb, _ = text_to_strokes("SIM 2\nREAL!", 0.0, 0.0, 0.05, style="sans")
    wb_task = DrawingTask("wb_sim2real", "font", fit_strokes_to_box(raw_wb, -0.36 * 0.46, -0.32 * 0.32, 0.36 * 0.46, 0.32 * 0.32))
    raw_es, _ = text_to_strokes("BURN\nCHAT!", 0.0, 0.0, 0.05, style="italic")
    es_task = DrawingTask("easel_italic", "font", fit_strokes_to_box(raw_es, -0.36 * 0.34, -0.32 * 0.25, 0.36 * 0.34, 0.32 * 0.25))

    scenes = [
        ("low_69cm", "LOW DESK 69cm (-11.5d) + PENCIL", "G1 crouches knees & pins loose rotated sheet with left Revo 2", low_desk, TOOLS["pencil"], build_openui_flowchart_task(0.28, 0.216, ("LOW", "69", "CM")), (0.0, 0.0, 0.0015)),
        ("tall_84cm", "TALL DESK 84cm (+11.5d) + PEN", "G1 stands tall & pins rotated loose sheet with left Revo 2", tall_desk, TOOLS["pen"], build_openui_flowchart_task(0.26, 0.20, ("HI", "84", "CM")), (0.0, 0.0, 0.0015)),
        ("angled_wb", "ANGLED BOARD (+13d) + MARKER", "Zero-oracle FK + 10Hz HHW002 RGB visual servoing", angled_wb, TOOLS["dry_erase"], wb_task, (-0.002, 0.0, 0.0015)),
        ("slanted_easel", "SLANTED EASEL (26d) + PENCIL", "Human dynamic tripod grasp under +2.5mm calib offset", easel, TOOLS["pencil"], es_task, (-0.0025, 0.0, 0.0015)),
    ]

    all_frames: List[np.ndarray] = []
    stats: Dict[str, Dict] = {}
    for tag, title, sub, surf, tool, task, coff in scenes:
        tmp = out_mp4.parent / f"_tmp_{tag}.mp4"
        res = record_policy_episode_mp4(
            tmp, surf, tool, task, stage_label=title,
            policy=policy, obs_rms=obs_rms, device=device,
            calib_offset_m=coff, sway_amp_m=0.002, frame_stride=9, fps=20, max_steps=4400,
        )
        stats[tag] = res
        all_frames.extend(_make_title_card(title, sub, secs=1.2))
        for fr in imageio.get_reader(str(tmp)):
            all_frames.append(fr)
        tmp.unlink(missing_ok=True)
    _write_mp4(all_frames, out_mp4, fps=20)
    return stats


def record_bimanual_paper_swap(out_mp4: Path, policy: ResidualActorCritic, obs_rms: RunningMeanStd, device: str) -> Dict:
    """Bi-manual loose paper: Pin & draw Sheet 1 -> Left Revo 2 swipes Sheet 1 away -> Pin & draw fresh Sheet 2!"""
    pp = make_surface_preset("paper_desk", width=0.28, height=0.216)
    task1 = build_openui_flowchart_task(pp.width, pp.height, ("ASK", "UI", "G1"), font_style="sans")
    raw2, _ = text_to_strokes("NEXT\nPAGE!", 0.0, 0.0, 0.05, style="sans")
    task2 = DrawingTask("page2", "font", fit_strokes_to_box(raw2, -0.34 * pp.width, -0.28 * pp.height, 0.34 * pp.width, 0.28 * pp.height))

    cfg = RLConfig(domain_randomize=False, canvas_res=(512, 384), enable_left_paper_pinning=True)
    env = G1PrecisionDrawEnv(cfg=cfg, fixed_surface=pp, fixed_tool=TOOLS["pen"], fixed_task=task1, seed=7)
    env.reset(surface=pp, tool=TOOLS["pen"], task=task1, full_task=True)
    assert env.sim is not None and env.ik is not None
    env.sim.calib_offset_m = np.array([0.0, 0.0, 0.002])
    env.sim.sway_amp_m = 0.002

    frames: List[np.ndarray] = []
    f1, r1 = _rollout_frames(env, policy, obs_rms, "SHEET 1: PIN LOOSE PAPER & DRAW", device=device, frame_stride=7)
    frames.extend(f1)

    # Bi-manual left Revo 2 sheet replacement!
    swap_step = [0]

    def _on_swap():
        swap_step[0] += 1
        if swap_step[0] % 3 == 0:
            v3d = env.sim.render("observer_cam", 480, 360)
            pip = env.sim.render_hand_closeup(176, 132)
            frames.append(_compose_hud_frame(v3d, env, "BI-MANUAL: LEFT REVO 2 SWAPS SHEET", {"progress": 0.5, "slip_mm": env.sim.get_tool_in_hand_state()[0] * 1000.0}, swap_step[0], hand_pip=pip))

    swapped = replace_paper_sheet(env.sim, env.ik, dt=0.02, on_step=_on_swap)

    # Draw Sheet 2 cleanly on the newly exposed fresh blank sheet underneath!
    from g1_draw.corpus.ui_widgets import plan_drawing_waypoints
    env.task = task2
    env.waypoints = plan_drawing_waypoints(
        task2.strokes_uv_m, step_m=0.0016, pen_up_z_m=0.028, touch_down_steps=5, lift_off_steps=5, travel_step_m=0.011
    )
    env.sim.canvas.render_target_strokes(task2.strokes_uv_m, ink_width_mm=env.sim.tool.ink_width_mm)
    env._wp_cursor = 0.0
    env._step_count = 0
    env._vis_uv_bias[:] = 0.0
    env._prev_pen_down = False
    env._stroke_contact_locked = False
    env._gate_wait = 0
    env._left_pin_z = -0.005
    assert env.admittance is not None
    env.admittance.reset()
    env._move_to_start_waypoint()
    f2, r2 = _rollout_frames(env, policy, obs_rms, "SHEET 2 (FRESH): PIN & DRAW", device=device, frame_stride=7)
    frames.extend(f2)
    env.close()

    _write_mp4(frames, out_mp4, fps=20)
    return {"sheet1": r1, "swapped": bool(swapped), "sheet2": r2}


def record_bimanual_whiteboard_erase(out_mp4: Path, policy: ResidualActorCritic, obs_rms: RunningMeanStd, device: str) -> Dict:
    """Bi-manual whiteboard: Draw OPENUI Card -> Left Revo 2 felt eraser wipes spotless -> Draw NEXT UI!"""
    wb = make_surface_preset("whiteboard", width=0.38, height=0.28)
    task1 = build_openui_card_task(wb.width, wb.height, "OPENUI", "RUN:", [("GO", "Run")], sketch_name="robot")
    raw2, _ = text_to_strokes("NEXT\nUI!", 0.0, 0.0, 0.05, style="sans")
    task2 = DrawingTask("wb_next", "font", fit_strokes_to_box(raw2, -0.34 * wb.width, -0.28 * wb.height, 0.34 * wb.width, 0.28 * wb.height))

    cfg = RLConfig(domain_randomize=False, canvas_res=(512, 384))
    env = G1PrecisionDrawEnv(cfg=cfg, fixed_surface=wb, fixed_tool=TOOLS["dry_erase"], fixed_task=task1, seed=7)
    env.reset(surface=wb, tool=TOOLS["dry_erase"], task=task1, full_task=True)
    assert env.sim is not None and env.ik is not None
    env.sim.calib_offset_m = np.array([-0.002, 0.0, 0.001])
    env.sim.sway_amp_m = 0.002

    frames: List[np.ndarray] = []
    f1, r1 = _rollout_frames(env, policy, obs_rms, "SCREEN 1: DRAW OPENUI CARD", device=device, frame_stride=8)
    frames.extend(f1)

    er_step = [0]

    def _on_erase():
        er_step[0] += 1
        if er_step[0] % 4 == 0:
            v3d = env.sim.render("observer_cam", 480, 360)
            pip = env.sim.render_hand_closeup(176, 132)
            frames.append(_compose_hud_frame(v3d, env, "BI-MANUAL: LEFT REVO 2 FELT ERASER", {"progress": 0.5, "slip_mm": env.sim.get_tool_in_hand_state()[0] * 1000.0}, er_step[0], hand_pip=pip))

    rem = erase_whiteboard_region(env.sim, env.ik, dt=0.02, on_step=_on_erase)

    from g1_draw.corpus.ui_widgets import plan_drawing_waypoints
    env.task = task2
    env.waypoints = plan_drawing_waypoints(
        task2.strokes_uv_m, step_m=0.0016, pen_up_z_m=0.028, touch_down_steps=5, lift_off_steps=5, travel_step_m=0.011
    )
    env.sim.canvas.clear()
    env.sim.canvas.render_target_strokes(task2.strokes_uv_m, ink_width_mm=env.sim.tool.ink_width_mm)
    env._wp_cursor = 0.0
    env._step_count = 0
    env._vis_uv_bias[:] = 0.0
    env._move_to_start_waypoint()
    f2, r2 = _rollout_frames(env, policy, obs_rms, "SCREEN 2: DRAW NEXT UI", device=device, frame_stride=9)
    frames.extend(f2)
    env.close()

    _write_mp4(frames, out_mp4, fps=20)
    return {"screen1": r1, "ink_remaining_after_erase": float(rem), "screen2": r2}


def record_svg_art_showcase(out_mp4: Path, policy: ResidualActorCritic, obs_rms: RunningMeanStd, device: str) -> Dict:
    """Showcase G1 drawing detailed vector illustrations on both whiteboard (space scene) and loose paper (cat sketch)."""
    from g1_draw.corpus import BUILTIN_SVGS, parse_svg_xml

    wb = make_surface_preset("whiteboard", width=0.40, height=0.28)
    space_task = DrawingTask(
        "space_scene", "svg",
        fit_strokes_to_box(parse_svg_xml(BUILTIN_SVGS["space_scene"]), -0.38 * wb.width, -0.36 * wb.height, 0.38 * wb.width, 0.36 * wb.height),
    )
    pp = make_surface_preset("paper_desk", width=0.28, height=0.216)
    cat_task = DrawingTask(
        "cat_sketch", "svg",
        fit_strokes_to_box(parse_svg_xml(BUILTIN_SVGS["cat"]), -0.28 * pp.width, -0.34 * pp.height, 0.36 * pp.width, 0.34 * pp.height),
    )

    tmp1 = out_mp4.parent / "_tmp_art_space.mp4"
    tmp2 = out_mp4.parent / "_tmp_art_cat.mp4"
    r1 = record_policy_episode_mp4(
        tmp1, wb, TOOLS["dry_erase"], space_task, stage_label="SVG ART: ROCKET + SATURN",
        policy=policy, obs_rms=obs_rms, device=device,
        calib_offset_m=(-0.002, 0.0, 0.001), sway_amp_m=0.002, frame_stride=9, fps=20, max_steps=4500,
    )
    r2 = record_policy_episode_mp4(
        tmp2, pp, TOOLS["pencil"], cat_task, stage_label="LOOSE PAPER ART: PENCIL CAT",
        policy=policy, obs_rms=obs_rms, device=device,
        calib_offset_m=(0.0, 0.0, 0.0015), sway_amp_m=0.002, frame_stride=9, fps=20, max_steps=4500,
    )
    frames: List[np.ndarray] = []
    frames.extend(_make_title_card("SVG ILLUSTRATION: ROCKET + SATURN", "Whiteboard + Dry-Erase Marker | Zero-Oracle Sim2Real Policy", secs=1.2))
    for fr in imageio.get_reader(str(tmp1)):
        frames.append(fr)
    frames.extend(_make_title_card("LOOSE PAPER ILLUSTRATION: #2 PENCIL CAT", "Bi-Manual Left Revo 2 Pinning + Human Dynamic Tripod Grasp", secs=1.2))
    for fr in imageio.get_reader(str(tmp2)):
        frames.append(fr)
    _write_mp4(frames, out_mp4, fps=20)
    tmp1.unlink(missing_ok=True)
    tmp2.unlink(missing_ok=True)
    return {"space_scene": r1, "cat_sketch": r2}


def record_flat_whiteboard_showcase(out_mp4: Path, policy: ResidualActorCritic, obs_rms: RunningMeanStd, device: str) -> Dict:
    """Showcase G1 drawing crisp small text + directional arrows on a whiteboard lying FLAT on a table!"""
    fwb = make_surface_preset("flat_whiteboard", width=0.34, height=0.22)
    fine_task = build_fine_arrows_and_text_task(fwb.width, fwb.height, font_style="sans")
    tmp1 = out_mp4.parent / "_tmp_flat_wb.mp4"
    r1 = record_policy_episode_mp4(
        tmp1, fwb, TOOLS["dry_erase"], fine_task, stage_label="FLAT TABLE WHITEBOARD: FINE TEXT + ARROWS",
        policy=policy, obs_rms=obs_rms, device=device,
        calib_offset_m=(0.0, 0.0, 0.0015), sway_amp_m=0.002, frame_stride=10, fps=20, max_steps=6500,
    )
    frames: List[np.ndarray] = []
    frames.extend(_make_title_card("FLAT WHITEBOARD ON TABLE", "Small Text (15-20mm) + Crisp 4-Way Arrows | Zero-Oracle RL", secs=1.2))
    for fr in imageio.get_reader(str(tmp1)):
        frames.append(fr)
    _write_mp4(frames, out_mp4, fps=20)
    tmp1.unlink(missing_ok=True)
    return {"flat_wb_fine": r1}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, default=Path("outputs/rl_precision_v2/best.pt"))
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/rl_precision_v2/showcases"))
    ap.add_argument("--device", type=str, default="cpu")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    policy, obs_rms, meta = load_checkpoint(args.checkpoint, device=args.device)
    policy.eval()
    print(f"Loaded checkpoint: {args.checkpoint} (meta update={meta.get('update')})", flush=True)

    print("1/6 Recording Flat Table Whiteboard Fine Text + Arrows Showcase...", flush=True)
    r_fwb = record_flat_whiteboard_showcase(args.out_dir / "DEMO_flat_table_whiteboard_fine.mp4", policy, obs_rms, args.device)
    print("  Flat WB:", r_fwb, flush=True)

    print("2/6 Recording Loose Paper Unpinned vs Pinned Ablation...", flush=True)
    r_abl = record_loose_paper_ablation(args.out_dir / "DEMO_loose_paper_unpinned_vs_pinned.mp4", policy, obs_rms, args.device)
    print("  Ablation:", r_abl, flush=True)

    print("3/6 Recording Randomized Boards & Table Heights Showcase...", flush=True)
    r_rnd = record_randomized_surfaces_reel(args.out_dir / "DEMO_randomized_boards_and_tables.mp4", policy, obs_rms, args.device)
    print("  Randomized:", r_rnd, flush=True)

    print("4/6 Recording SVG Art & Illustrations Showcase...", flush=True)
    r_art = record_svg_art_showcase(args.out_dir / "DEMO_svg_art_masterpiece.mp4", policy, obs_rms, args.device)
    print("  SVG Art:", r_art, flush=True)

    print("5/6 Recording Bi-Manual Loose Paper Pin + Sheet Swap...", flush=True)
    r_swp = record_bimanual_paper_swap(args.out_dir / "DEMO_bimanual_paper_swap_sim2real.mp4", policy, obs_rms, args.device)
    print("  Paper swap:", r_swp, flush=True)

    print("6/6 Recording Bi-Manual Whiteboard Draw + Felt Erase...", flush=True)
    r_era = record_bimanual_whiteboard_erase(args.out_dir / "DEMO_bimanual_whiteboard_erase_sim2real.mp4", policy, obs_rms, args.device)
    print("  Whiteboard erase:", r_era, flush=True)

    import json
    (args.out_dir / "showcase_metrics.json").write_text(
        json.dumps({"flat_wb": r_fwb, "ablation": r_abl, "randomized": r_rnd, "svg_art": r_art, "paper_swap": r_swp, "whiteboard_erase": r_era}, indent=2)
    )
    print("ALL SHOWCASE VIDEOS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
