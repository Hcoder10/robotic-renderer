"""Crisp H.264 MP4 video recorder with 3D G1+Revo2 view, live physical ink overlay, and telemetry HUD."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import cv2
import imageio.v2 as imageio
import numpy as np
import torch

from ..corpus import (
    BUILTIN_SVGS,
    DrawingTask,
    build_fine_arrows_and_text_task,
    build_openui_card_task,
    build_openui_flowchart_task,
    fit_strokes_to_box,
    parse_svg_xml,
    text_to_strokes,
)
from ..sim import SurfaceConfig, ToolConfig, TOOLS, make_surface_preset
from .drawing_env import G1PrecisionDrawEnv, RLConfig
from .ppo_trainer import ResidualActorCritic, RunningMeanStd


def _compose_hud_frame(
    view_3d: np.ndarray,
    env: G1PrecisionDrawEnv,
    stage_label: str,
    step_info: Dict,
    step_idx: int,
    hand_pip: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compose crisp 960x440 dashboard frame: [3D G1+Revo2 (+ Tripod PiP) | Live Ink vs Target] + HUD banners."""
    assert env.sim is not None
    pw, ph = 480, 360
    left = cv2.resize(view_3d, (pw, ph), interpolation=cv2.INTER_AREA)

    # Overlay live zoomed-in BrainCo Revo 2 Human Tripod Grasp PiP in top-left of 3D view!
    if hand_pip is not None:
        pip_w, pip_h = 176, 132
        pip = cv2.resize(hand_pip, (pip_w, pip_h), interpolation=cv2.INTER_AREA)
        x0, y0 = 8, 8
        left[y0 : y0 + pip_h, x0 : x0 + pip_w] = pip
        cv2.rectangle(left, (x0, y0), (x0 + pip_w, y0 + pip_h), (85, 220, 255), 2)
        cv2.rectangle(left, (x0 + 1, y0 + 1), (x0 + 122, y0 + 17), (18, 22, 30), -1)
        cv2.putText(left, "REVO 2 TRIPOD", (x0 + 6, y0 + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (125, 235, 255), 1, cv2.LINE_AA)

    # Right panel: live canvas ink with faint green target guide underneath & red smudges
    c = env.sim.canvas
    ink_vis = c.rgb.copy()
    tgt_only = (c.target_mask > 127) & (c.ink_mask <= 0.15)
    ink_vis[tgt_only] = np.array([170, 230, 180], dtype=np.uint8)
    smudge_px = c.smudge_mask > 0.15
    ink_vis[smudge_px] = np.array([225, 65, 65], dtype=np.uint8)
    right = cv2.resize(ink_vis, (pw, ph), interpolation=cv2.INTER_AREA)

    # Subtle divider line between 3D view & canvas view
    mid_bar = np.hstack([left, right])
    mid_bar[:, pw - 1 : pw + 1] = 45

    # Top header banner (40 px)
    top = np.full((40, pw * 2, 3), 22, dtype=np.uint8)
    s = env.sim.surface
    extra = f" H={s.center[2]*100:.0f}cm" if s.is_horizontal else f" yaw={np.rad2deg(s.yaw_rad):+.0f}d"
    surf_tag = f"{s.kind.upper()} ({s.width*100:.0f}x{s.height*100:.0f}cm{extra}) | {env.sim.tool.name.upper()}"
    cv2.putText(top, stage_label, (14, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (85, 220, 255), 2, cv2.LINE_AA)
    cv2.putText(top, surf_tag, (475, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 225, 232), 1, cv2.LINE_AA)

    # Bottom telemetry bar (40 px)
    bot = np.full((40, pw * 2, 3), 26, dtype=np.uint8)
    f_n = float(step_info.get("f_normal", 0.0))
    slip_mm = float(step_info.get("slip_mm", 0.0))
    err_mm = float(step_info.get("dist_uv_mm", 0.0))
    prog = float(step_info.get("progress", 0.0))
    dropped = bool(step_info.get("dropped", False))
    rt = env.sim.get_revo2_tactile("right")
    tact_sum = float(np.sum(rt))
    p_drift = float(step_info.get("paper_drift_mm", 0.0))
    pin_f = float(step_info.get("left_pin_force", 0.0))

    # Progress bar along very top of bottom strip
    bar_w = int(np.clip(prog, 0.0, 1.0) * (pw * 2))
    bot[0:4, :bar_w] = np.array([65, 215, 130], dtype=np.uint8)

    slip_col = (80, 230, 120) if slip_mm < 15.0 else ((255, 200, 70) if slip_mm < 40.0 else (240, 75, 75))
    if s.reset_mode == "replace_sheet":
        p_col = (80, 230, 120) if p_drift < 4.0 else ((255, 200, 70) if p_drift < 20.0 else (240, 75, 75))
        status = f"Paper:{p_drift:4.1f}mm Pin:{pin_f:3.0f}N"
        txt_l = f"Step {step_idx:3d} ({prog*100:3.0f}%) | Err:{err_mm:4.1f}mm | Fn:{f_n:3.1f}N | Slip:{slip_mm:4.1f}mm | Tact:{tact_sum:3.0f}N"
        cv2.putText(bot, txt_l, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 238, 242), 1, cv2.LINE_AA)
        cv2.putText(bot, status, (705, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.50, p_col, 2, cv2.LINE_AA)
    else:
        status = "DROPPED!" if dropped else f"Slip: {slip_mm:4.1f}mm"
        txt_l = f"Step {step_idx:3d} ({prog*100:4.0f}%) | TipErr: {err_mm:4.1f}mm | Fn: {f_n:4.2f}N | Revo2 Tactile: {tact_sum:4.1f}N"
        cv2.putText(bot, txt_l, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 238, 242), 1, cv2.LINE_AA)
        cv2.putText(bot, status, (760, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.54, slip_col, 2, cv2.LINE_AA)

    return np.vstack([top, mid_bar, bot])


def _compose_summary_card(
    last_frame: np.ndarray,
    stage_label: str,
    metrics,
    max_slip_mm: float,
    dropped: bool,
) -> np.ndarray:
    """Overlay crisp final precision score card inside right panel (zero text clipping!)."""
    out = last_frame.copy()
    h, w, _ = out.shape
    x0, x1 = 488, w - 8
    y0, y1 = h - 108, h - 46
    box = out[y0:y1, x0:x1].copy()
    overlay = np.full_like(box, 18)
    out[y0:y1, x0:x1] = cv2.addWeighted(box, 0.22, overlay, 0.78, 0)
    cv2.rectangle(out, (x0, y0), (x1, y1), (85, 220, 255), 1)
    l1 = f"{stage_label} | Chamfer: {metrics.chamfer_mm:.2f}mm | IoU: {metrics.iou:.2f}"
    l2 = (
        f"Rec@1.5: {metrics.target_recall_1_5mm*100:.0f}% | Rec@3: {metrics.target_recall_3mm*100:.0f}% | "
        f"Smudge: {metrics.smudge_ratio*100:.1f}% | Slip: {max_slip_mm:.1f}mm {'DROP' if dropped else 'HELD'}"
    )
    cv2.putText(out, l1, (x0 + 8, y0 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (245, 248, 252), 1, cv2.LINE_AA)
    cv2.putText(
        out, l2, (x0 + 8, y0 + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
        (135, 242, 165) if not dropped else (255, 110, 110), 1, cv2.LINE_AA,
    )
    return out


def record_policy_episode_mp4(
    out_mp4: Path,
    surface: SurfaceConfig,
    tool: ToolConfig,
    task: DrawingTask,
    stage_label: str,
    policy: Optional[ResidualActorCritic] = None,
    obs_rms: Optional[RunningMeanStd] = None,
    device: str = "cpu",
    calib_offset_m: Tuple[float, float, float] = (0.002, 0.0, 0.001),
    sway_amp_m: float = 0.002,
    frame_stride: int = 4,
    fps: int = 20,
    max_steps: int = 9500,
    enable_left_paper_pinning: bool = True,
) -> Dict[str, float]:
    """Roll out baseline or trained RL policy on an exact benchmark task and write a compact H.264 MP4."""
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cfg = RLConfig(
        domain_randomize=False,
        canvas_res=(512, 384),
        enable_left_paper_pinning=enable_left_paper_pinning,
    )
    env = G1PrecisionDrawEnv(cfg=cfg, fixed_surface=surface, fixed_tool=tool, fixed_task=task, seed=7)
    obs, _ = env.reset(surface=surface, tool=tool, task=task, full_task=True)
    assert env.sim is not None
    env.sim.calib_offset_m = np.asarray(calib_offset_m, dtype=np.float64)
    env.sim.sway_amp_m = float(sway_amp_m)

    frames: List[np.ndarray] = []
    max_slip_mm = 0.0
    max_paper_drift_mm = 0.0
    dropped = False
    info: Dict = {}

    for step_i in range(max_steps):
        if policy is None or obs_rms is None:
            act = np.zeros(env.act_dim, dtype=np.float32)
        else:
            n_obs = obs_rms.normalize(obs)
            act = policy.act_deterministic(torch.as_tensor(n_obs, device=device).unsqueeze(0)).squeeze(0).cpu().numpy()

        obs, _, term, trunc, info = env.step(act)
        max_slip_mm = max(max_slip_mm, float(info.get("slip_mm", 0.0)))
        max_paper_drift_mm = max(max_paper_drift_mm, float(info.get("paper_drift_mm", 0.0)))
        dropped = dropped or bool(info.get("dropped", False))

        if step_i % frame_stride == 0 or term or trunc or step_i == max_steps - 1:
            img3d = env.sim.render("observer_cam", 480, 360)
            pip = env.sim.render_hand_closeup(176, 132)
            frames.append(_compose_hud_frame(img3d, env, stage_label, info, step_i, hand_pip=pip))
        if term or trunc:
            break

    metrics = env.sim.canvas.compute_metrics()
    if frames:
        end_card = _compose_summary_card(frames[-1], stage_label, metrics, max_slip_mm, dropped)
        # Hold summary card for 1.5s
        for _ in range(int(fps * 1.5)):
            frames.append(end_card)

    writer = imageio.get_writer(
        str(out_mp4),
        fps=fps,
        codec="libx264",
        quality=7,
        pixelformat="yuv420p",
        macro_block_size=1,
    )
    for fr in frames:
        writer.append_data(fr)
    writer.close()
    env.close()

    return {
        "chamfer_mm": float(metrics.chamfer_mm),
        "iou": float(metrics.iou),
        "recall_1_5mm": float(metrics.target_recall_1_5mm),
        "recall_3mm": float(metrics.target_recall_3mm),
        "precision_3mm": float(metrics.ink_precision_3mm),
        "smudge_ratio": float(metrics.smudge_ratio),
        "force_ok": float(metrics.force_in_band_ratio),
        "max_slip_mm": float(max_slip_mm),
        "max_paper_drift_mm": float(max_paper_drift_mm),
        "dropped": float(dropped),
    }


def make_standard_benchmarks() -> List[Tuple[str, SurfaceConfig, ToolConfig, DrawingTask, Tuple[float, float, float]]]:
    """Held-out sim2real benchmark suite across randomized whiteboards, loose paper desk heights, and slanted easel."""
    # 1) Whiteboard + Dry-Erase: Compact interactive OpenUI Card (title + button + robot)
    wb = make_surface_preset("whiteboard", width=0.38, height=0.28)
    wb_task = build_openui_card_task(
        wb.width, wb.height,
        title="OPENUI",
        subtitle="RUN:",
        buttons=[("GO", "Run action")],
        sketch_name="robot",
        font_style="sans",
    )

    # 2) Loose Paper on Standard Desk + Bi-Manual Left-Hand Pinning + Gel Pen: OpenUI Flowchart (ASK -> UI -> G1)
    pp = make_surface_preset("paper_desk", width=0.28, height=0.216)
    pp_task = build_openui_flowchart_task(pp.width, pp.height, nodes=("ASK", "UI", "G1"), font_style="sans")

    # 3) Randomized Low 70cm Table + Rotated (-11 deg) Loose Paper + Left Pinning + #2 Pencil
    low_pp = SurfaceConfig(
        kind="paper_desk",
        width=0.28,
        height=0.216,
        center=(0.37, -0.09, 0.70),
        tilt_from_vertical_rad=np.pi / 2.0,
        yaw_rad=-0.19,
        desk_friction_mu=0.22,
        border_width=0.012,
        surface_rgb=(252, 251, 246),
    )
    low_task = build_openui_flowchart_task(low_pp.width, low_pp.height, nodes=("LOW", "70", "CM"), font_style="sans")

    # 4) Slanted Easel + Graphite Pencil: Italic "BURN CHAT!" under +2.5mm RGB calibration offset
    es = make_surface_preset("easel", width=0.34, height=0.25)
    raw_txt, _ = text_to_strokes("BURN\nCHAT!", 0.0, 0.0, 0.05, style="italic")
    es_strokes = fit_strokes_to_box(raw_txt, -0.36 * es.width, -0.32 * es.height, 0.36 * es.width, 0.32 * es.height)
    es_task = DrawingTask("easel_italic", "font", es_strokes)

    # 5) Flat Whiteboard on Table + Dry-Erase Marker: Fine Small Text (15-20mm) + 4-Way Crisp Arrows!
    fwb = make_surface_preset("flat_whiteboard", width=0.34, height=0.22)
    fwb_task = build_fine_arrows_and_text_task(fwb.width, fwb.height, font_style="sans")

    return [
        ("flat_wb_fine", fwb, TOOLS["dry_erase"], fwb_task, (0.0, 0.0, 0.0015)),
        ("whiteboard_card", wb, TOOLS["dry_erase"], wb_task, (-0.002, 0.0, 0.001)),
        ("paper_flowchart", pp, TOOLS["pen"], pp_task, (0.0, 0.0, 0.002)),
        ("low_desk_pencil", low_pp, TOOLS["pencil"], low_task, (0.0, 0.0, 0.0015)),
        ("easel_pencil", es, TOOLS["pencil"], es_task, (-0.0025, 0.0, 0.0015)),
    ]


def stitch_progression_reel(
    clip_paths: Sequence[Path],
    out_mp4: Path,
    fps: int = 20,
) -> None:
    """Concatenate milestone MP4 clips into a single clean progression video showing RL improving over time."""
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(
        str(out_mp4),
        fps=fps,
        codec="libx264",
        quality=7,
        pixelformat="yuv420p",
        macro_block_size=1,
    )
    for cp in clip_paths:
        if not cp.exists():
            continue
        reader = imageio.get_reader(str(cp))
        for frame in reader:
            writer.append_data(frame)
        reader.close()
    writer.close()
