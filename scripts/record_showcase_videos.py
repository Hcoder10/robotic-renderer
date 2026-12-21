"""Record full H.264 MP4 showcase videos: bi-manual paper swap, whiteboard draw+erase, and clean RL progression."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional
import cv2
import imageio.v2 as imageio
import numpy as np
import torch

from g1_draw.control import erase_whiteboard_region, replace_paper_sheet
from g1_draw.corpus import (
    BUILTIN_SVGS,
    DrawingTask,
    build_openui_card_task,
    build_openui_flowchart_task,
    fit_strokes_to_box,
    parse_svg_xml,
    plan_drawing_waypoints,
)
from g1_draw.rl import G1PrecisionDrawEnv, RLConfig, stitch_progression_reel
from g1_draw.rl.ppo_trainer import ResidualActorCritic, RunningMeanStd, load_checkpoint
from g1_draw.rl.video_recorder import _compose_hud_frame, _compose_summary_card
from g1_draw.sim import TOOLS, make_surface_preset


def _write_mp4(path: Path, frames: List[np.ndarray], fps: int = 20) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    w = imageio.get_writer(
        str(path), fps=fps, codec="libx264", quality=7, pixelformat="yuv420p", macro_block_size=1
    )
    for f in frames:
        w.append_data(f)
    w.close()


def _policy_act(
    obs: np.ndarray,
    env: G1PrecisionDrawEnv,
    policy: Optional[ResidualActorCritic],
    obs_rms: Optional[RunningMeanStd],
) -> np.ndarray:
    if policy is None or obs_rms is None:
        return np.zeros(env.act_dim, dtype=np.float32)
    n_obs = obs_rms.normalize(obs)
    return policy.act_deterministic(torch.as_tensor(n_obs, device="cpu").unsqueeze(0)).squeeze(0).cpu().numpy()


def record_bimanual_paper_swap_mp4(
    out_mp4: Path,
    policy: Optional[ResidualActorCritic] = None,
    obs_rms: Optional[RunningMeanStd] = None,
) -> None:
    """Sheet 1 Flowchart -> Left Revo 2 silicone sheet swap -> Fresh Sheet 2 Rocket SVG (with Tripod PiP)."""
    surf = make_surface_preset("paper_desk", width=0.28, height=0.216)
    tool = TOOLS["pen"]
    flow_task = build_openui_flowchart_task(surf.width, surf.height, nodes=("ASK", "UI", "G1"), font_style="sans")
    env = G1PrecisionDrawEnv(RLConfig(domain_randomize=False, canvas_res=(512, 384)), fixed_surface=surf, fixed_tool=tool, fixed_task=flow_task)
    obs, _ = env.reset(surface=surf, tool=tool, task=flow_task, full_task=True)
    assert env.sim is not None and env.ik is not None

    frames: List[np.ndarray] = []
    # 1) Draw Flowchart on Sheet 1
    max_slip = 0.0
    for st in range(1100):
        obs, _, term, trunc, info = env.step(_policy_act(obs, env, policy, obs_rms))
        max_slip = max(max_slip, float(info.get("slip_mm", 0.0)))
        if st % 5 == 0 or term or trunc:
            pip = env.sim.render_hand_closeup(176, 132)
            frames.append(_compose_hud_frame(env.sim.render("observer_cam", 480, 360), env, "SHEET 1: OPENUI FLOWCHART", info, st, hand_pip=pip))
        if term or trunc:
            break
    m1 = env.sim.canvas.compute_metrics()
    card1 = _compose_summary_card(frames[-1], "SHEET 1 DONE", m1, max_slip, False)
    frames.extend([card1] * 22)
    print(f"  [Paper Sheet 1] Chamfer={m1.chamfer_mm:.2f}mm | Rec@3mm={m1.target_recall_3mm*100:.1f}% | IoU={m1.iou:.2f} | MaxSlip={max_slip:.1f}mm", flush=True)

    # 2) Left Revo 2 hand peels & slides Sheet 1 onto discard tray -> fresh Sheet 2!
    sw_i = [0]
    def _on_swap():
        if sw_i[0] % 3 == 0:
            frames.append(
                _compose_hud_frame(
                    env.sim.render("observer_cam", 480, 360),
                    env,
                    "LEFT REVO 2: SWAPPING PAPER SHEET",
                    {"f_normal": 0.0, "slip_mm": 0.0, "dist_uv_mm": 0.0, "progress": min(1.0, sw_i[0] / 95.0), "dropped": False},
                    sw_i[0],
                )
            )
        sw_i[0] += 1

    swapped = replace_paper_sheet(env.sim, env.ik, on_step=_on_swap)
    print(f"  [Paper Swap] Swapped={swapped} | Active sheet={env.sim.active_sheet_idx}", flush=True)

    # 3) Draw Rocket SVG on fresh Sheet 2!
    raw_rocket = parse_svg_xml(BUILTIN_SVGS["rocket"])
    fitted = fit_strokes_to_box(raw_rocket, -0.36 * surf.width, -0.36 * surf.height, 0.36 * surf.width, 0.36 * surf.height)
    rocket_task = DrawingTask("svg_rocket", "svg", fitted)
    env.task = rocket_task
    env.waypoints = plan_drawing_waypoints(rocket_task.strokes_uv_m, step_m=0.0026, pen_up_z_m=0.030, touch_down_steps=6, lift_off_steps=6)
    env.sim.canvas.render_target_strokes(rocket_task.strokes_uv_m, ink_width_mm=tool.ink_width_mm)
    env.admittance.reset()
    env._wp_cursor = 0.0
    env._step_count = 0
    env._move_to_start_waypoint()
    g_pos = env.sim.data.site_xpos[env.sim.right_grasp_site]
    g_rot = env.sim.data.site_xmat[env.sim.right_grasp_site].reshape(3, 3)
    env.sim._settled_tool_local = g_rot.T @ (env.sim.data.site_xpos[env.sim.tool_grip_site] - g_pos)
    obs = env._get_obs()

    max_slip2 = 0.0
    for st in range(1100):
        obs, _, term, trunc, info = env.step(_policy_act(obs, env, policy, obs_rms))
        max_slip2 = max(max_slip2, float(info.get("slip_mm", 0.0)))
        if st % 5 == 0 or term or trunc:
            pip = env.sim.render_hand_closeup(176, 132)
            frames.append(_compose_hud_frame(env.sim.render("observer_cam", 480, 360), env, "SHEET 2: ROCKET SVG", info, st, hand_pip=pip))
        if term or trunc:
            break
    m2 = env.sim.canvas.compute_metrics()
    card2 = _compose_summary_card(frames[-1], "SHEET 2 DONE", m2, max_slip2, False)
    frames.extend([card2] * 30)
    print(f"  [Paper Sheet 2] Chamfer={m2.chamfer_mm:.2f}mm | Rec@3mm={m2.target_recall_3mm*100:.1f}% | IoU={m2.iou:.2f} | MaxSlip={max_slip2:.1f}mm", flush=True)

    _write_mp4(out_mp4, frames, fps=20)
    env.close()


def record_bimanual_whiteboard_erase_mp4(
    out_mp4: Path,
    policy: Optional[ResidualActorCritic] = None,
    obs_rms: Optional[RunningMeanStd] = None,
) -> None:
    """Whiteboard + Real Dry-Erase Marker OpenUI Card (Tripod Grasp) -> Left Revo 2 Real Felt Eraser Wipe."""
    surf = make_surface_preset("whiteboard", width=0.38, height=0.28)
    tool = TOOLS["dry_erase"]
    card_task = build_openui_card_task(
        surf.width, surf.height, title="OPENUI", subtitle="PICK:", buttons=[("GO", "Run")], sketch_name="robot", font_style="sans"
    )
    env = G1PrecisionDrawEnv(RLConfig(domain_randomize=False, canvas_res=(512, 384)), fixed_surface=surf, fixed_tool=tool, fixed_task=card_task)
    obs, _ = env.reset(surface=surf, tool=tool, task=card_task, full_task=True)
    assert env.sim is not None and env.ik is not None

    frames: List[np.ndarray] = []
    max_slip = 0.0
    dropped = False
    for st in range(1950):
        obs, _, term, trunc, info = env.step(_policy_act(obs, env, policy, obs_rms))
        max_slip = max(max_slip, float(info.get("slip_mm", 0.0)))
        dropped = dropped or bool(info.get("dropped", False))
        if st % 6 == 0 or term or trunc:
            pip = env.sim.render_hand_closeup(176, 132)
            frames.append(_compose_hud_frame(env.sim.render("observer_cam", 480, 360), env, "WHITEBOARD: OPENUI CARD", info, st, hand_pip=pip))
        if term or trunc:
            break
    m1 = env.sim.canvas.compute_metrics()
    card1 = _compose_summary_card(frames[-1], "WHITEBOARD CARD", m1, max_slip, dropped)
    frames.extend([card1] * 24)
    print(f"  [Whiteboard Card] Chamfer={m1.chamfer_mm:.2f}mm | Rec@3mm={m1.target_recall_3mm*100:.1f}% | MaxSlip={max_slip:.1f}mm | Dropped={dropped}", flush=True)

    # Left Revo 2 real felt eraser wipes the whiteboard!
    er_i = [0]
    def _on_erase():
        if er_i[0] % 5 == 0:
            frames.append(
                _compose_hud_frame(
                    env.sim.render("observer_cam", 480, 360),
                    env,
                    "LEFT REVO 2: ERASING WHITEBOARD",
                    {"f_normal": 0.0, "slip_mm": 0.0, "dist_uv_mm": 0.0, "progress": min(1.0, er_i[0] / 260.0), "dropped": False},
                    er_i[0],
                )
            )
        er_i[0] += 1

    rem = erase_whiteboard_region(env.sim, env.ik, on_step=_on_erase)
    frames.extend([frames[-1]] * 25)
    print(f"  [Whiteboard Erase] Remaining ink={rem*100:.1f}%", flush=True)
    _write_mp4(out_mp4, frames, fps=20)
    env.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rl-dir", type=Path, default=Path("outputs/rl_tripod"))
    args = parser.parse_args()

    vdir = args.rl_dir / "videos"
    vdir.mkdir(parents=True, exist_ok=True)
    ckpt = args.rl_dir / "best.pt"
    policy, obs_rms = (None, None)
    if ckpt.exists():
        policy, obs_rms, _ = load_checkpoint(ckpt, device="cpu")
        print(f"Loaded trained RL policy from {ckpt}", flush=True)

    print("\n=== Recording Bi-Manual Paper Swap Showcase MP4 (Human Tripod + RL) ===", flush=True)
    record_bimanual_paper_swap_mp4(vdir / "DEMO_bimanual_paper_swap_tripod.mp4", policy=policy, obs_rms=obs_rms)

    print("\n=== Recording Bi-Manual Whiteboard + Erase Showcase MP4 (Human Tripod + RL) ===", flush=True)
    record_bimanual_whiteboard_erase_mp4(vdir / "DEMO_bimanual_whiteboard_erase_tripod.mp4", policy=policy, obs_rms=obs_rms)

    for p in sorted(vdir.glob("*.mp4")):
        print(f"  MP4: {p.name:44s}  {p.stat().st_size / 1e6:5.2f} MB", flush=True)


if __name__ == "__main__":
    main()
