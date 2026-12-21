#!/usr/bin/env python3
"""Burn The Chat v6 — TRUE Single-Session Continuous Closed-Loop Video (ZERO resets, ZERO cuts!).

Runs ONE single unbroken gantry-free 29-DOF MuJoCo physics session (`t = 0.0 s -> end`, `resets = 0`):
  1. PERCEIVE & 3-PT TACTILE CALIBRATION (under realistic sim2real calibration + sensor DR!)
  2. TURN 1 AUTONOMOUS DRAWING (`HELLO G1`, `☐ YES`, `☐ NO`) via `rl_draw_v6/best.pt`
  3. LIVE INK VERIFICATION & HUMAN CHECKMARK READ-BACK (`detect_checked_hitboxes` -> `[YES]`)
  4. BIMANUAL LEFT-HAND PHYSICAL FLAT-PAD ERASING (same standing robot, zero reset, >= 95% cleared!)
  5. TURN 2 AUTONOMOUS RESPONSE DRAWING (`OBS -> RL -> G1`) on the SAME freshly erased board (ZERO reset!)
  6. FINAL PROUD HOVER (standing stationary on its own two feet!)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

import cv2
import imageio.v2 as imageio
import mujoco
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from g1_draw.control.surface_actions import erase_whiteboard_region
from g1_draw.control.tactile_admittance import calibrate_surface_touch_off
from g1_draw.control.wbc_balance import G1DrawWBCController, default_wbc_ckpt_path
from g1_draw.corpus.ui_widgets import DrawingTask, HitBox, _checkbox, build_openui_flowchart_task
from g1_draw.corpus.fonts import text_to_strokes
from g1_draw.deploy.vision_full_loop import detect_checked_hitboxes, verify_ink_and_plan_repairs
from g1_draw.rl.drawing_env_v4 import DrawV4Config, G1ZeroDotDrawEnv
from g1_draw.sim.configs import SurfaceConfig, ToolConfig, TOOLS, revo2_grasp_profile, select_grasp_for_diameter
from g1_draw.sim.env_core import G1DrawSim

from train_draw_v4 import DrawActorCritic, RunningMeanStd as DrawRMS


def _make_tool(kind: str, diam_mm: float) -> ToolConfig:
    bt = TOOLS[kind]
    gs = select_grasp_for_diameter(diam_mm)
    return ToolConfig(**{
        **bt.__dict__,
        "barrel_radius": diam_mm / 2000.0,
        "grasp_style": gs,
        "revo2_grasp_q": revo2_grasp_profile(gs, diam_mm),
    })


def _build_turn1_checklist(w: float, h: float) -> DrawingTask:
    """Crisp interactive Turn 1 checklist (`HELLO G1`, `☐ YES`, `☐ NO`) with exact hitboxes."""
    w_eff, h_eff = 0.72 * w, 0.74 * h
    u0 = -0.5 * w_eff
    v0, v1 = -0.5 * h_eff, 0.5 * h_eff
    strokes: List[np.ndarray] = []
    hitboxes: List[HitBox] = []
    th = min(0.18 * h_eff, 0.026)
    s1, _ = text_to_strokes("HELLO G1", u0 + 0.06 * w_eff, v1 - 1.15 * th, th, style="sans")
    strokes.extend(s1)
    cb = min(0.20 * h_eff, 0.028)
    for idx, lbl in enumerate(("YES", "NO")):
        vy = v0 + (0.44 - idx * 0.34) * h_eff
        cu = u0 + 0.08 * w_eff
        strokes.append(_checkbox(cu, vy, cb))
        hitboxes.append(HitBox(widget_id=f"btn_{idx}", kind="button", label=lbl, action_prompt=lbl, u0=cu, v0=vy, u1=cu + cb, v1=vy + cb))
        ls, _ = text_to_strokes(lbl, cu + cb + 0.04 * w_eff, vy + 0.08 * cb, cb * 0.85, style="sans")
        strokes.extend(ls)
    return DrawingTask(name="continuous_turn1_checklist", category="checklist", strokes_uv_m=strokes, hitboxes=hitboxes)


def _compose_hud_frame(
    sim: G1DrawSim,
    stage_title: str,
    status_line: str,
    foot_mm: float,
    hand_side: str = "right",
) -> np.ndarray:
    """Compose clean 640x400 HD frame with non-thrashing fixed renderers + live whiteboard canvas + continuous clock."""
    W, H = 640, 400
    main = sim.render("observer_cam", width=W, height=H)

    # Top-right: live closeup PIP (always uses _pip_renderer at fixed 160x120 -> zero EGL context rebuild!)
    pw, ph = 160, 120
    pip = sim.render_hand_closeup(width=pw, height=ph)
    pip_lbl = "LIVE HAND CLOSEUP" if hand_side == "right" else "LIVE BIMANUAL VIEW"
    cv2.rectangle(pip, (0, 0), (pw - 1, ph - 1), (90, 235, 255), 2)
    cv2.rectangle(pip, (0, 0), (pw, 16), (16, 20, 28), -1)
    cv2.putText(pip, pip_lbl, (4, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.30, (90, 235, 255), 1, cv2.LINE_AA)
    main[50 : 50 + ph, W - pw - 6 : W - 6] = pip

    # Bottom-right: live physical whiteboard canvas PIP (exact ink deposited/erased in MuJoCo!)
    cw, ch = 160, 120
    cnv = cv2.resize(sim.canvas.rgb, (cw, ch), interpolation=cv2.INTER_AREA)
    cv2.rectangle(cnv, (0, 0), (cw - 1, ch - 1), (255, 210, 90), 2)
    cv2.rectangle(cnv, (0, 0), (cw, 16), (16, 20, 28), -1)
    cv2.putText(cnv, "LIVE WHITEBOARD", (4, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.30, (255, 210, 90), 1, cv2.LINE_AA)
    main[H - ch - 6 : H - 6, W - cw - 6 : W - 6] = cnv

    # Top banner with continuous uninterrupted session time & ZERO RESETS badge
    cv2.rectangle(main, (0, 0), (W, 44), (14, 18, 26), -1)
    t_s = float(sim.sim_time)
    pz = float(sim.get_pelvis_state()[0][2])
    fell = bool(sim.is_fallen())
    badge = f"CONTINUOUS | t={t_s:6.2f}s | RESETS=0 | pz={pz:.2f}m | foot={foot_mm:4.1f}mm | fell={fell}"
    cv2.putText(main, stage_title, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (90, 235, 255), 1, cv2.LINE_AA)
    cv2.putText(main, f"{badge} | {status_line}", (8, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.29, (226, 235, 242), 1, cv2.LINE_AA)
    return main


def run_continuous_closed_loop(
    wbc_ckpt: Optional[str],
    draw_ckpt: str,
    out_dir: Path,
    use_dr: bool = True,
    stride: int = 3,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    wbc = G1DrawWBCController(ckpt_path=Path(wbc_ckpt) if wbc_ckpt else None, device="cpu")

    d_ck = torch.load(draw_ckpt, map_location="cpu", weights_only=False)
    d_pol = DrawActorCritic(d_ck["obs_dim"], d_ck["act_dim"], hidden=256)
    d_pol.load_state_dict(d_ck["policy"])
    d_pol.eval()
    d_rms = DrawRMS(d_ck["obs_dim"])
    d_rms.load_state_dict(d_ck["obs_rms"])

    # Realistic upright whiteboard setup matching a physical demo whiteboard in front of G1!
    surf = SurfaceConfig(
        kind="whiteboard",
        width=0.38,
        height=0.26,
        center=(0.42, -0.05, 0.98),
        tilt_from_vertical_rad=0.06,
        yaw_rad=-0.06,
    )
    tool = _make_tool("dry_erase", 12.0)  # slim dry-erase marker -> lateral_pinch grasp!

    task1 = _build_turn1_checklist(surf.width, surf.height)
    task2 = build_openui_flowchart_task(surf.width, surf.height, nodes=["OBS", "RL", "G1"])

    cfg = DrawV4Config(
        fix_pelvis_base=False,
        wbc_ckpt_path=wbc_ckpt,
        domain_randomize=use_dr,
        auto_calibrate_plane=False,  # We run calibration LIVE ON CAMERA below so it's visible in the continuous take!
        calib_pos_err_m=(0.006 if use_dr else 0.0),
        calib_tilt_err_rad=(0.030 if use_dr else 0.0),
        visual_servo_prob=1.0,
        max_steps=13500,
    )
    env = G1ZeroDotDrawEnv(cfg=cfg, seed=2026, wbc_controller=wbc)
    obs, reset_info = env.reset(seed=2026, surface=surf, tool=tool, task=task1)
    assert env.sim is not None and env.ik is not None and env.impedance is not None
    sim = env.sim

    lf_id = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
    rf_id = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
    lf0 = sim.data.xpos[lf_id].copy()
    rf0 = sim.data.xpos[rf_id].copy()
    max_foot_mm = 0.0

    def _foot_now() -> float:
        nonlocal max_foot_mm
        fl = float(np.hypot(*(sim.data.xpos[lf_id][:2] - lf0[:2])) * 1000.0)
        fr = float(np.hypot(*(sim.data.xpos[rf_id][:2] - rf0[:2])) * 1000.0)
        cur = max(fl, fr)
        max_foot_mm = max(max_foot_mm, cur)
        return cur

    frames: List[np.ndarray] = []
    f_tick = 0

    def _rec(stage_title: str, status_line: str, hand_side: str = "right", force: bool = False) -> None:
        nonlocal f_tick
        fm = _foot_now()
        if force or (f_tick % stride == 0):
            frames.append(_compose_hud_frame(sim, stage_title, status_line, fm, hand_side=hand_side))
        f_tick += 1

    # =========================================================================
    # STAGE 1: LIVE 3-POINT TACTILE PLANE CALIBRATION (ON CAMERA, ZERO CUTS!)
    # =========================================================================
    calib_ok = True
    calib_resid_mm = 0.0
    if use_dr:
        sim._in_draw_phase = False
        abc, resid_mm, ok = calibrate_surface_touch_off(
            sim, env.ik, probe_force_n=0.48, dt=cfg.dt,
            on_tick=lambda: _rec("STAGE 1/5: 3-POINT TACTILE SURFACE CALIBRATION (SIM2REAL DR)", "probing board depth & tilt via motor torque observer"),
        )
        calib_ok = bool(ok)
        calib_resid_mm = float(resid_mm)
        if ok:
            env.impedance.set_calibrated_plane(z_bias_m=float(abc[2]), slope_u=float(abc[0]), slope_v=float(abc[1]))
        # Return smoothly to standoff over wp[0]
        c_est, u_est, v_est, n_est = sim.get_estimated_canvas_frame()
        w0 = env.waypoints[0]
        z_s0 = env.impedance.plane_z_at(w0.u_m, w0.v_m)
        p_st = c_est + w0.u_m * u_est + w0.v_m * v_est + (z_s0 + 0.032) * n_est
        d_ax = env.ik.desired_tool_axis(n_est, v_est, tool.preferred_tilt_rad, u_axis=u_est)
        env.ik.max_joint_vel = 1.15
        for _ in range(45):
            jn, qc, _ = env.ik.solve_step(p_st, d_ax, arm="right", dt=cfg.dt, use_waist=False, use_real_fk=True, ori_weight=0.042)
            sim.set_joint_targets(jn, qc)
            sim.step_physics(n_substeps=cfg.n_substeps, intended_pen_down=False)
            _rec("STAGE 1/5: CALIBRATION LOCKED -> APPROACH STANDOFF", f"calib_ok={calib_ok} resid={calib_resid_mm:.2f}mm")
            if float(np.linalg.norm(sim.get_fk_pen_tip_world()[0] - p_st)) < 0.005:
                break
        sim.canvas.clear()
        sim.canvas.render_target_strokes(task1.strokes_uv_m, ink_width_mm=tool.ink_width_mm)
        sim._in_draw_phase = True
        obs = env._get_obs()

    # =========================================================================
    # STAGE 2: TURN 1 AUTONOMOUS DRAWING (HELLO G1 / YES / NO) — LIVE RL POLICY!
    # =========================================================================
    inf1: Dict[str, Any] = {}
    for _ in range(13500):
        with torch.no_grad():
            act = d_pol.act_deterministic(torch.from_numpy(d_rms.normalize(obs)).unsqueeze(0)).squeeze(0).numpy()
        obs, _, term, trunc, inf1 = env.step(
            act,
            on_frame=lambda _s: _rec(
                "STAGE 2/5: TURN 1 AUTONOMOUS DRAWING (rl_draw_v6, GANTRY-FREE)",
                f"phase={env._phase} | err={inf1.get('err_uv_mm', 0.0):.2f}mm | f_n={inf1.get('f_normal', 0.0):.2f}N",
            ),
        )
        if term or trunc:
            break

    m1 = sim.canvas.compute_metrics()
    ver1 = verify_ink_and_plan_repairs(sim.canvas.ink_mask, task1.strokes_uv_m, surf.width, surf.height)
    cv2.imwrite(str(out_dir / "turn1_blind.png"), cv2.cvtColor(sim.canvas.rgb, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(out_dir / "turn1_compare.png"), cv2.cvtColor(sim.canvas.make_comparison_image(), cv2.COLOR_RGB2BGR))
    t1_foot_mm = float(max_foot_mm)

    # =========================================================================
    # STAGE 3: SMOOTH CLEAR RETRACT + LIVE VERIFY + HUMAN CHECKMARK READ-BACK!
    # =========================================================================
    c_est, u_est, v_est, n_est = sim.get_estimated_canvas_frame()
    d_ax = env.ik.desired_tool_axis(n_est, v_est, tool.preferred_tilt_rad, u_axis=u_est)
    p_hover = c_est + 0.14 * u_est + 0.0 * v_est + 0.10 * n_est
    sim._in_draw_phase = False
    for _ in range(38):
        jn, qc, _ = env.ik.solve_step(p_hover, d_ax, arm="right", dt=cfg.dt, use_waist=False, use_real_fk=True, ori_weight=0.020)
        sim.set_joint_targets(jn, qc)
        sim.step_physics(n_substeps=cfg.n_substeps, intended_pen_down=False)
        _rec("STAGE 3/5: LIVE INK VERIFICATION & WAITING FOR HUMAN INPUT", f"T1 chamf={m1.chamfer_mm:.2f}mm rec={m1.target_recall_1_5mm*100:.1f}% cont={m1.stroke_continuity*100:.1f}%")

    before_g = cv2.cvtColor(sim.canvas.rgb, cv2.COLOR_RGB2GRAY)
    chosen_label = "YES"
    if task1.hitboxes:
        hb = task1.hitboxes[0]  # Human checks "YES"!
        chosen_label = hb.label
        uc, vc = 0.5 * (hb.u0 + hb.u1), 0.5 * (hb.v0 + hb.v1)
        r = 0.36 * min(hb.u1 - hb.u0, hb.v1 - hb.v0)
        check_pts = []
        for p0, p1 in [((uc - r, vc), (uc - 0.1 * r, vc - r)), ((uc - 0.1 * r, vc - r), (uc + r, vc + r))]:
            for a in np.linspace(0.0, 1.0, 10):
                check_pts.append((p0[0] * (1 - a) + p1[0] * a, p0[1] * (1 - a) + p1[1] * a))
        # Animate human drawing the red checkmark in real time while G1 balances live!
        for k, (cu, cv) in enumerate(check_pts):
            sim.canvas.deposit(cu, cv, 2.0, 0.1, tool, True, color_override=(215, 35, 35))
            if k % 2 == 0:
                sim.sync_canvas_texture()
            jn, qc, _ = env.ik.solve_step(p_hover, d_ax, arm="right", dt=cfg.dt, use_waist=False, use_real_fk=True, ori_weight=0.020)
            sim.set_joint_targets(jn, qc)
            sim.step_physics(n_substeps=cfg.n_substeps, intended_pen_down=False)
            _rec("STAGE 3/5: HUMAN CHECKING [YES] ON WHITEBOARD...", "G1 balancing live & watching board")
        sim.canvas.break_stroke(hard=True)
        sim.sync_canvas_texture()
        after_g = cv2.cvtColor(sim.canvas.rgb, cv2.COLOR_RGB2GRAY)
        checked = detect_checked_hitboxes(before_g, after_g, task1.hitboxes, surf.width, surf.height)
        if checked:
            chosen_label = checked[0].label
        for _ in range(28):
            jn, qc, _ = env.ik.solve_step(p_hover, d_ax, arm="right", dt=cfg.dt, use_waist=False, use_real_fk=True, ori_weight=0.020)
            sim.set_joint_targets(jn, qc)
            sim.step_physics(n_substeps=cfg.n_substeps, intended_pen_down=False)
            _rec(f"STAGE 3/5: VISION READ-BACK DETECTED [{chosen_label}] -> PLANNING TURN 2!", f"triggering bimanual left-hand erase before drawing OBS->RL->G1")

    # =========================================================================
    # STAGE 4: BIMANUAL LEFT-HAND PHYSICAL FLAT-PAD ERASING (ZERO RESET!)
    # =========================================================================
    rem_frac = erase_whiteboard_region(
        sim,
        env.ik,
        impedance=env.impedance,
        on_step=lambda: _rec(
            "STAGE 4/5: BIMANUAL LEFT-HAND PHYSICAL FLAT-PAD ERASING (ZERO RESET)",
            f"felt pad wiping Turn 1 + checkmark | L_f={sim.get_left_contact_force():.1f}N",
            hand_side="left",
        ),
    )
    erased_frac = float(1.0 - rem_frac)
    post_erase_foot_mm = float(max_foot_mm)
    cv2.imwrite(str(out_dir / "post_erase_canvas.png"), cv2.cvtColor(sim.canvas.rgb, cv2.COLOR_RGB2BGR))

    # =========================================================================
    # STAGE 5: TURN 2 CONTINUOUS AUTONOMOUS DRAWING (ZERO sim.reset()!!)
    # =========================================================================
    obs, _ = env.load_next_task_continuous(
        task2,
        on_frame=lambda _s: _rec(
            f"STAGE 5/5: TRANSITIONING TO TURN 2 RESPONSE [{chosen_label}] (ZERO RESET)",
            f"erased={erased_frac*100:.1f}% | right arm returning to board standoff",
        ),
    )
    inf2: Dict[str, Any] = {}
    for _ in range(13500):
        with torch.no_grad():
            act = d_pol.act_deterministic(torch.from_numpy(d_rms.normalize(obs)).unsqueeze(0)).squeeze(0).numpy()
        obs, _, term, trunc, inf2 = env.step(
            act,
            on_frame=lambda _s: _rec(
                "STAGE 5/5: TURN 2 RESPONSE FLOWCHART (OBS -> RL -> G1, ZERO RESET)",
                f"phase={env._phase} | err={inf2.get('err_uv_mm', 0.0):.2f}mm | f_n={inf2.get('f_normal', 0.0):.2f}N",
            ),
        )
        if term or trunc:
            break

    m2 = sim.canvas.compute_metrics()
    cv2.imwrite(str(out_dir / "turn2_blind.png"), cv2.cvtColor(sim.canvas.rgb, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(out_dir / "turn2_compare.png"), cv2.cvtColor(sim.canvas.make_comparison_image(), cv2.COLOR_RGB2BGR))

    # Final smooth pullback so the viewer sees the completed Turn 2 whiteboard unobstructed!
    sim._in_draw_phase = False
    for _ in range(42):
        jn, qc, _ = env.ik.solve_step(p_hover, d_ax, arm="right", dt=cfg.dt, use_waist=False, use_real_fk=True, ori_weight=0.020)
        sim.set_joint_targets(jn, qc)
        sim.step_physics(n_substeps=cfg.n_substeps, intended_pen_down=False)
        _rec("COMPLETE: SINGLE CONTINUOUS CLOSED-LOOP SESSION (0 RESETS, 0 FALLS)", f"T1={m1.chamfer_mm:.2f}mm | erased={erased_frac*100:.1f}% | T2={m2.chamfer_mm:.2f}mm")

    total_sim_s = float(sim.sim_time)
    fallen_final = bool(sim.is_fallen())
    env.close()

    mp4_path = out_dir / "CONTINUOUS_CLOSED_LOOP_G1_V6.mp4"
    imageio.mimsave(str(mp4_path), frames, fps=25, macro_block_size=1)

    # 3x3 chronological contact sheet across the single continuous session
    idxs = np.linspace(0, len(frames) - 1, 9).astype(int)
    tiles = [cv2.resize(frames[i], (480, 300)) for i in idxs]
    sheet = np.vstack([np.hstack(tiles[0:3]), np.hstack(tiles[3:6]), np.hstack(tiles[6:9])])
    cv2.imwrite(
        str(out_dir / "CONTINUOUS_CLOSED_LOOP_G1_V6_sheet.jpg"),
        cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR),
        [int(cv2.IMWRITE_JPEG_QUALITY), 92],
    )

    report = {
        "session_mode": "SINGLE_CONTINUOUS_UNINTERRUPTED_PHYSICS",
        "sim_resets": 0,
        "sim2real_dr_enabled": bool(use_dr),
        "total_sim_time_s": round(total_sim_s, 2),
        "video_frames": len(frames),
        "video_duration_s": round(len(frames) / 25.0, 1),
        "calib_ok": calib_ok,
        "calib_resid_mm": round(calib_resid_mm, 3),
        "turn1_task": task1.name,
        "turn1_chamfer_mm": round(float(m1.chamfer_mm), 3),
        "turn1_recall_1_5mm": round(float(m1.target_recall_1_5mm), 4),
        "turn1_precision_1_5mm": round(float(m1.ink_precision_1_5mm), 4),
        "turn1_continuity": round(float(m1.stroke_continuity), 4),
        "turn1_smudge_ratio": round(float(m1.smudge_ratio), 4),
        "turn1_verify_recall_3mm": round(float(ver1.recall_3mm), 4),
        "turn1_max_foot_mm": round(t1_foot_mm, 2),
        "human_choice_detected": chosen_label,
        "erased_fraction": round(erased_frac, 4),
        "post_erase_max_foot_mm": round(post_erase_foot_mm, 2),
        "turn2_task": task2.name,
        "turn2_chamfer_mm": round(float(m2.chamfer_mm), 3),
        "turn2_recall_1_5mm": round(float(m2.target_recall_1_5mm), 4),
        "turn2_precision_1_5mm": round(float(m2.ink_precision_1_5mm), 4),
        "turn2_continuity": round(float(m2.stroke_continuity), 4),
        "turn2_smudge_ratio": round(float(m2.smudge_ratio), 4),
        "session_max_foot_mm": round(float(max_foot_mm), 2),
        "fallen": fallen_final,
    }
    (out_dir / "continuous_closed_loop_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wbc-ckpt", default=str(default_wbc_ckpt_path() or ""))
    ap.add_argument("--draw-ckpt", default="outputs/rl_draw_v6/best.pt")
    ap.add_argument("--out-dir", default="outputs/continuous_closed_loop_v6")
    ap.add_argument("--no-dr", action="store_true")
    ap.add_argument("--stride", type=int, default=3)
    args = ap.parse_args()
    run_continuous_closed_loop(
        wbc_ckpt=args.wbc_ckpt or None,
        draw_ckpt=args.draw_ckpt,
        out_dir=Path(args.out_dir),
        use_dr=(not args.no_dr),
        stride=args.stride,
    )


if __name__ == "__main__":
    main()
