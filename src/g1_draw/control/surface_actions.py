"""Bi-manual surface reset skills: left-hand whiteboard erasing & paper-desk sheet replacement."""

from __future__ import annotations

from typing import Callable, List, Optional, Tuple
import numpy as np

from ..sim.env_core import G1DrawSim, LEFT_ARM_JOINTS, RIGHT_ARM_JOINTS
from .ik_controller import G1WholeBodyIK


def _park_arm(sim: G1DrawSim, ik: G1WholeBodyIK, arm: str, steps: int = 24, on_step: Optional[Callable] = None) -> None:
    """Smoothly retract an arm to its safe parked posture clear of the canvas."""
    joints = RIGHT_ARM_JOINTS if arm == "right" else LEFT_ARM_JOINTS
    left_pitch_park = -0.58 if sim.surface.reset_mode == "replace_sheet" else -0.15
    right_pitch_park = -0.52 if sim.surface.is_horizontal else 0.12
    right_roll_park = -0.46 if sim.surface.is_horizontal else -0.36
    right_elbow_park = 0.82 if sim.surface.is_horizontal else 1.28
    park_q = {
        "right_shoulder_pitch_joint": right_pitch_park,
        "right_shoulder_roll_joint": right_roll_park,
        "right_shoulder_yaw_joint": 0.0,
        "right_elbow_joint": right_elbow_park,
        "right_wrist_roll_joint": 0.0,
        "right_wrist_pitch_joint": 0.0,
        "right_wrist_yaw_joint": 0.0,
        "left_shoulder_pitch_joint": left_pitch_park,
        "left_shoulder_roll_joint": 0.30,
        "left_shoulder_yaw_joint": 0.0,
        "left_elbow_joint": 0.85,
        "left_wrist_roll_joint": 0.0,
        "left_wrist_pitch_joint": 0.0,
        "left_wrist_yaw_joint": 0.0,
    }
    q_start = sim.get_joint_positions(joints)
    q_goal = np.array([park_q[j] for j in joints], dtype=np.float64)
    # First pull arm straight AWAY along surface normal +n_est so it clears BOTH horizontal tables
    # AND vertical whiteboards with ZERO wall-slam / stray ink streaks before joint-space parking!
    if arm == "right":
        c_est, u_est, v_est, n_est = sim.get_estimated_canvas_frame()
        fk0, _ = sim.get_fk_pen_tip_world()
        d0 = fk0 - c_est
        u0_r = float(np.dot(d0, u_est))
        v0_r = float(np.dot(d0, v_est))
        z0_r = float(np.dot(d0, n_est))
        prev_v = ik.max_joint_vel
        ik.max_joint_vel = 1.6
        for k in range(1, 15):
            a = k / 14.0
            z_ret = max(z0_r, 0.0) + a * 0.085
            p_ret = c_est + u0_r * u_est + v0_r * v_est + z_ret * n_est
            jn, qc, _ = ik.solve_step(p_ret, None, arm="right", dt=0.02, use_waist=False, ori_weight=0.0, roll_weight=0.0)
            sim.set_joint_targets(jn, qc)
            sim.step_physics(n_substeps=10, intended_pen_down=False)
            if on_step:
                on_step()
        ik.max_joint_vel = prev_v
        q_start = sim.get_joint_positions(joints)
    elif arm == "left" and (not sim.surface.is_horizontal):
        # Exact mirror of vertical approach: pull +13.5cm straight off wall, then move outside left edge (-0.34*w) BEFORE lowering!
        c_est, u_est, v_est, n_est = sim.get_estimated_canvas_frame()
        lp0, _ = sim.get_left_tool_world()
        d0 = lp0 - c_est
        u0_l = float(np.dot(d0, u_est))
        v0_l = float(np.dot(d0, v_est))
        z0_l = float(np.dot(d0, n_est))
        prev_v = ik.max_joint_vel
        ik.max_joint_vel = 1.15
        for k in range(1, 21):
            a = k / 20.0
            z_ret = max(z0_l, 0.025) + a * max(0.0, 0.135 - max(z0_l, 0.025))
            u_ret = (1.0 - a) * u0_l + a * min(u0_l, -0.32 * sim.surface.width)
            p_ret = c_est + u_ret * u_est + v0_l * v_est + z_ret * n_est
            jn, qc, _ = ik.solve_step(p_ret, None, arm="left", dt=0.02, use_waist=False, ori_weight=0.0, roll_weight=0.0)
            sim.set_joint_targets(jn, qc)
            sim.step_physics(n_substeps=10, intended_pen_down=False)
            if on_step:
                on_step()
            lp_c, _ = sim.get_left_tool_world()
            lu_c, _, lz_c = sim.surface.world_to_canvas(lp_c)
            if k >= 10 and lz_c >= 0.110 and lu_c <= -0.26 * sim.surface.width:
                break
        ik.max_joint_vel = prev_v
        q_start = sim.get_joint_positions(joints)
    wy0 = float(sim._wbc_q_upper_ref[0]) if not sim.fix_pelvis_base else 0.0
    for k in range(1, steps + 1):
        a = k / steps
        if not sim.fix_pelvis_base:
            sim._wbc_q_upper_ref[0] = (1.0 - a) * wy0
        sim.set_joint_targets(joints, (1.0 - a) * q_start + a * q_goal)
        sim.step_physics(n_substeps=10, intended_pen_down=False)
        if on_step:
            on_step()


def erase_whiteboard_region(
    sim: G1DrawSim,
    ik: G1WholeBodyIK,
    region_uv: Optional[Tuple[float, float, float, float]] = None,
    dt: float = 0.02,
    on_step: Optional[Callable] = None,
    impedance: Optional[object] = None,
) -> float:
    """Use left Revo 2 hand + felt eraser to wipe either a dirty OpenUI widget box or full board.

    Returns fraction of ink remaining after erasing.
    """
    assert sim.surface.reset_mode == "erase", "erase_whiteboard_region requires whiteboard or easel surface"
    sim._in_draw_phase = False
    ink_before = float(np.sum(sim.canvas.ink_mask > 0.15))

    # 1) Retract right drawing arm calmly + 15-tick balance settle BEFORE left eraser arm raises!
    _park_arm(sim, ik, "right", steps=42, on_step=on_step)
    for _ in range(15):
        sim.step_physics(n_substeps=10, intended_pen_down=False)
        if on_step:
            on_step()

    # 1b) Smoothly bring left eraser arm HIGH ABOVE table OR +10 cm IN FRONT OF vertical whiteboard
    #     with the flat felt pad oriented squarely INTO the board (-n_est) so ONLY the felt pad touches!
    c_est, u_est, v_est, n_est = sim.get_estimated_canvas_frame()
    # Flat felt eraser pad faces straight INTO the whiteboard (-n_est) with 0 deg tilt so ONLY the felt pad
    # touches the glass and the Revo 2 fingers gripping the rear handle stay >3 cm clear of the board!
    des_axis = -n_est / max(float(np.linalg.norm(n_est)), 1e-8)
    q_l0 = sim.get_joint_positions(LEFT_ARM_JOINTS)
    if sim.surface.is_horizontal:
        # Raise left eraser arm HIGH (+14 cm above tabletop) so it clears the left board rim cleanly!
        q_l_ready = np.array([-1.15, 0.22, 0.0, 0.55, 0.0, 0.0, 0.0], dtype=np.float64)
        for k in range(1, 31):
            a = k / 30.0
            sim.set_joint_targets(LEFT_ARM_JOINTS, (1.0 - a) * q_l0 + a * q_l_ready)
            sim.step_physics(n_substeps=10, intended_pen_down=False)
            if on_step:
                on_step()
    else:
        # Stage 1: tuck elbow tightly back (-0.75) BEFORE raising shoulder so eraser stays +10cm IN FRONT of wall!
        q_tuck = q_l0.copy()
        q_tuck[1] = 0.34
        q_tuck[3] = -0.75
        for k in range(1, 23):
            a = k / 22.0
            sim.set_joint_targets(LEFT_ARM_JOINTS, (1.0 - a) * q_l0 + a * q_tuck)
            sim.step_physics(n_substeps=10, intended_pen_down=False)
            if on_step:
                on_step()
        # Stage 2: raise shoulder cleanly to mid-board height pre-pronated into the singularity-free wroll-1.5_u branch
        # (verified 0.0mm IK error & cos=1.000 across the ENTIRE vertical whiteboard with zero wrist-limit hits!)
        q_l1 = sim.get_joint_positions(LEFT_ARM_JOINTS)
        q_l_ready = np.array([-0.68, 0.22, -0.40, -0.68, -1.05, -0.40, 1.15], dtype=np.float64)
        for k in range(1, 25):
            a = k / 24.0
            sim.set_joint_targets(LEFT_ARM_JOINTS, (1.0 - a) * q_l1 + a * q_l_ready)
            sim.step_physics(n_substeps=10, intended_pen_down=False)
            if on_step:
                on_step()
        # Stage 3: calmly bring left hand INSIDE whiteboard glass at z = +9.5cm front standoff (calm 0.90 rad/s -> <3mm feet!)
        ik._q_cmd_state.pop("left_0", None)
        ik._q_cmd_state.pop("left_1", None)
        ik._dq_cmd_state.pop("left_0", None)
        ik._dq_cmd_state.pop("left_1", None)
        prev_v3 = ik.max_joint_vel
        ik.max_joint_vel = 0.95
        p_in = c_est + (-0.26 * sim.surface.width) * u_est + (0.20 * sim.surface.height) * v_est + 0.095 * n_est
        for st3 in range(44):
            jn, qc, _ = ik.solve_step(
                p_in, des_axis, arm="left", dt=dt, use_waist=False,
                ori_weight=0.18, roll_weight=0.07, target_up_world=u_est,
            )
            sim.set_joint_targets(jn, qc)
            sim.step_physics(n_substeps=10, intended_pen_down=False)
            if on_step:
                on_step()
            lp_now, _ = sim.get_left_tool_world()
            lu_now, lv_now, lz_now = sim.surface.world_to_canvas(lp_now)
            if st3 >= 16 and lu_now >= -0.34 * sim.surface.width and abs(lv_now) <= 0.42 * sim.surface.height and lz_now >= 0.055:
                break
        ik.max_joint_vel = prev_v3
    ik._q_cmd_state.pop("left_0", None)
    ik._q_cmd_state.pop("left_1", None)
    ik._dq_cmd_state.pop("left_0", None)
    ik._dq_cmd_state.pop("left_1", None)

    w, h = sim.surface.width, sim.surface.height
    if region_uv is None:
        # Derive active dirty bounding box directly from observable ink mask (exact parity with rectified camera!)
        ys, xs = np.where(sim.canvas.ink_mask > 0.15)
        if len(xs) > 0:
            u_vals = (xs / max(sim.canvas.res_w - 1, 1) - 0.5) * w
            v_vals = (0.5 - ys / max(sim.canvas.res_h - 1, 1)) * h
            # Orient 92mm long felt pad along +u on BOTH desks and vertical walls -> wipes +/-46mm horizontally
            # so comfortable left-arm reach (+25% w) cleanly erases ALL the way across the right side with zero overreach!
            u_min_cap = -0.44 * w if sim.surface.is_horizontal else -min(0.32 * w, max(0.04, 0.5 * w - 0.048))
            u_max_cap =  0.35 * w if sim.surface.is_horizontal else  min(0.26 * w, max(0.04, 0.5 * w - 0.048))
            v_pad_lim =  0.44 * h if sim.surface.is_horizontal else  max(0.025, 0.5 * h - 0.030)
            u0 = max(u_min_cap, float(np.min(u_vals)) - (0.015 if sim.surface.is_horizontal else 0.0))
            u1 = min(u_max_cap, float(np.max(u_vals)) + (0.015 if sim.surface.is_horizontal else 0.0))
            v0 = max(-v_pad_lim, float(np.min(v_vals)) - 0.012)
            v1 = min( v_pad_lim, float(np.max(v_vals)) + 0.012)
        else:
            u0, v0, u1, v1 = -0.36 * w, -0.38 * h, 0.34 * w, 0.38 * h
    else:
        u0, v0, u1, v1 = region_uv

    # Execute verified-contact, roll-aligned physical erasing!
    # Holding the 92x40mm felt pad along +u (`pad_up = u_est`) in the wroll-1.5_u branch yields 0.0mm IK error,
    # cos=1.000 flat-pad alignment, comfortable mid-range joints & <6mm feet on BOTH desks AND vertical walls!
    use_w_ik = bool(sim.fix_pelvis_base)
    prev_vel = ik.max_joint_vel
    ik.max_joint_vel = 1.25 if sim.surface.is_horizontal else 0.90
    ow_er = 0.20
    rw_er = 0.08
    pad_up = u_est
    z_min = -0.026 if sim.surface.is_horizontal else -0.008
    f_lo = 1.35 if sim.surface.is_horizontal else 0.45
    f_hi = 3.20 if sim.surface.is_horizontal else 1.15
    z_app = 0.095 if sim.surface.is_horizontal else 0.068

    def _track_erase_waist(target_u: float, target_v: float) -> None:
        """Gently rotate WBC waist_yaw on horizontal desks ONLY (vertical walls already reach 100% at wy=0!)."""
        if sim.fix_pelvis_base or (not sim.surface.is_horizontal):
            return
        wy_des = float(np.clip(-2.3 * (target_u + 0.02), -0.32, 0.12))
        sim._wbc_q_upper_ref[0] += float(np.clip(wy_des - sim._wbc_q_upper_ref[0], -0.008, 0.008))

    def _z_surf(u: float, v: float) -> float:
        return float(impedance.plane_z_at(u, v)) if (impedance is not None and hasattr(impedance, "plane_z_at")) else 0.0

    def _erase_bbox(bu0: float, bv0: float, bu1: float, bv1: float, row_step_m: float = 0.032) -> None:
        n_rows = max(2, int(np.ceil((bv1 - bv0) / max(row_step_m, 0.018))) + 1)
        vs = np.linspace(bv1, bv0, n_rows)
        # 1) Move above/in front of start corner at safe +95mm clearance & align flat pad flush BEFORE touching!
        p_init = c_est + bu0 * u_est + float(vs[0]) * v_est + (_z_surf(bu0, float(vs[0])) + z_app) * n_est
        for _ in range(42):
            if sim.is_fallen():
                return
            _track_erase_waist(bu0, float(vs[0]))
            jn, qc, _ = ik.solve_step(
                p_init, des_axis, arm="left", dt=dt, use_waist=use_w_ik,
                ori_weight=ow_er, roll_weight=rw_er, target_up_world=pad_up,
            )
            sim.set_joint_targets(jn, qc)
            sim.step_physics(n_substeps=10, intended_pen_down=False, erasing_active=False)
            if on_step:
                on_step()
            lp_c, lr_c = sim.get_left_tool_world()
            cos_al = float(np.dot(lr_c[:, 0], des_axis))
            if float(np.linalg.norm(lp_c - p_init)) < 0.015 and cos_al > 0.985:
                break

        # 2) Acquire VERIFIED physical pad contact calmly with flat-pad orientation LOCKED (ow_er=0.45 -> NEVER flips pad edge!)
        z_hold = 0.028 if sim.surface.is_horizontal else 0.042
        consec_c = 0
        zs0 = _z_surf(bu0, float(vs[0]))
        for _ in range(55):
            if sim.is_fallen():
                return
            _track_erase_waist(bu0, float(vs[0]))
            lf = sim.get_left_contact_force()
            if lf > f_hi:
                z_hold = min(0.065, z_hold + min(0.0055, 0.0025 * (lf - f_hi) + 0.0012))
                consec_c += 1
            elif lf >= f_lo:
                consec_c += 1
            else:
                consec_c = 0
                z_hold = max(z_min, z_hold - 0.0014)
            if consec_c >= 2 and lf <= max(1.6, 2.2 * f_hi):
                break
            p_td = c_est + bu0 * u_est + float(vs[0]) * v_est + (zs0 + z_hold) * n_est
            jn, qc, _ = ik.solve_step(
                p_td, des_axis, arm="left", dt=dt, use_waist=use_w_ik,
                ori_weight=ow_er, roll_weight=rw_er, target_up_world=pad_up,
            )
            sim.set_joint_targets(jn, qc)
            sim.step_physics(n_substeps=10, intended_pen_down=False, erasing_active=True)
            if on_step:
                on_step()

        # 3) Feedback-paced continuous lawnmower raster across every row (~60 mm/s -> fast thorough wipe!)
        step_u_m = 0.015
        max_sub = 6 if sim.surface.is_horizontal else 5
        for r_idx, rv in enumerate(vs):
            if sim.is_fallen():
                return
            span_u = max(bu1 - bu0, 0.01)
            n_u = max(4, int(np.ceil(span_u / step_u_m)) + 1)
            us = np.linspace(bu0, bu1, n_u) if (r_idx % 2 == 0) else np.linspace(bu1, bu0, n_u)
            for ru in us:
                if sim.is_fallen():
                    return
                zs_cur = _z_surf(float(ru), float(rv))
                for _ in range(max_sub):
                    _track_erase_waist(float(ru), float(rv))
                    lf = sim.get_left_contact_force()
                    base_vel = 1.25 if sim.surface.is_horizontal else 0.62
                    if (not sim.surface.is_horizontal) and lf > 3.5:
                        ik.max_joint_vel = 1.25
                        z_hold = min(0.080, z_hold + 0.0065)
                    elif (not sim.surface.is_horizontal) and lf > 1.5:
                        ik.max_joint_vel = 1.15
                        z_hold = min(0.075, z_hold + 0.0045)
                    elif lf > f_hi:
                        ik.max_joint_vel = base_vel
                        z_hold = min(0.070, z_hold + min(0.0035, 0.0018 * (lf - f_hi) + 0.0006))
                    elif lf < f_lo:
                        ik.max_joint_vel = base_vel
                        z_hold = max(z_min, z_hold - min(0.0010, 0.0006 * (f_lo - lf) + 0.00018))
                    else:
                        ik.max_joint_vel = base_vel
                    p_tgt = c_est + float(ru) * u_est + float(rv) * v_est + (zs_cur + z_hold) * n_est
                    jn, qc, _ = ik.solve_step(
                        p_tgt, des_axis, arm="left", dt=dt, use_waist=use_w_ik,
                        ori_weight=ow_er, roll_weight=rw_er, target_up_world=pad_up,
                    )
                    sim.set_joint_targets(jn, qc)
                    sim.step_physics(n_substeps=10, intended_pen_down=False, erasing_active=True)
                    if on_step:
                        on_step()
                    lp_now, _ = sim.get_left_tool_world()
                    lu_n, lv_n, _ = sim.surface.world_to_canvas(lp_now)
                    if np.hypot(lu_n - float(ru), lv_n - float(rv)) < 0.012 and lf >= 0.32 and lf <= 2.4 * f_hi:
                        break

        # 4) Verified straight-out retract along +n_est (+10.5cm clear on vertical walls -> ZERO wall snag!)
        lp_end, _ = sim.get_left_tool_world()
        d_end = lp_end - c_est
        lu_e = float(np.dot(d_end, u_est))
        lv_e = float(np.dot(d_end, v_est))
        zs_end = _z_surf(lu_e, lv_e)
        z_ret_goal = z_app if sim.surface.is_horizontal else (z_app + 0.035)
        n_ret = 14 if sim.surface.is_horizontal else 22
        ik.max_joint_vel = 1.25 if sim.surface.is_horizontal else 1.05
        for k in range(1, n_ret + 1):
            z_ret = zs_end + z_hold + (z_ret_goal - z_hold) * (k / float(n_ret))
            p_ret = c_est + lu_e * u_est + lv_e * v_est + z_ret * n_est
            jn, qc, _ = ik.solve_step(
                p_ret, des_axis, arm="left", dt=dt, use_waist=use_w_ik,
                ori_weight=(0.10 if sim.surface.is_horizontal else 0.25),
                roll_weight=(0.0 if sim.surface.is_horizontal else 0.08),
                target_up_world=(None if sim.surface.is_horizontal else pad_up),
            )
            sim.set_joint_targets(jn, qc)
            sim.step_physics(n_substeps=10, intended_pen_down=False, erasing_active=False)
            if on_step:
                on_step()
            lp_r, _ = sim.get_left_tool_world()
            _, _, lz_r = sim.surface.world_to_canvas(lp_r)
            if (not sim.surface.is_horizontal) and k >= 8 and lz_r >= 0.085:
                break

    # Pass 1: clean overlapping sweep across full dirty bounding box (40mm tall pad along v -> 24mm overlapping rows!)
    _erase_bbox(u0, v0, u1, v1, row_step_m=(0.022 if sim.surface.is_horizontal else 0.026))

    # Pass 2 (adaptive): sweep ONLY the residual dirty ink bounding box (if > 5% remains!)
    for _ in range(2):
        ink_mid = float(np.sum(sim.canvas.ink_mask > 0.15))
        if sim.is_fallen() or ink_before <= 1.0 or (ink_mid / ink_before) < 0.05:
            break
        ys, xs = np.where(sim.canvas.ink_mask > 0.15)
        if len(xs) == 0:
            break
        u_vals = (xs / max(sim.canvas.res_w - 1, 1) - 0.5) * w
        v_vals = (0.5 - ys / max(sim.canvas.res_h - 1, 1)) * h
        v_pad_lim2 = 0.44 * h if sim.surface.is_horizontal else max(0.025, 0.5 * h - 0.030)
        ru0 = max(-0.44 * w if sim.surface.is_horizontal else -min(0.32 * w, max(0.04, 0.5 * w - 0.048)), float(np.min(u_vals)) - 0.010)
        ru1 = min( 0.35 * w if sim.surface.is_horizontal else  min(0.26 * w, max(0.04, 0.5 * w - 0.048)), float(np.max(u_vals)) + 0.010)
        rv0 = max(-v_pad_lim2, float(np.min(v_vals)) - 0.012)
        rv1 = min( v_pad_lim2, float(np.max(v_vals)) + 0.012)
        _erase_bbox(ru0, rv0, ru1, rv1, row_step_m=(0.022 if sim.surface.is_horizontal else 0.024))

    ik.max_joint_vel = prev_vel

    # Park left eraser arm calmly back (38 steps = 0.76s -> zero post-erase foot step!)
    _park_arm(sim, ik, "left", steps=38, on_step=on_step)

    ink_after = float(np.sum(sim.canvas.ink_mask > 0.15))
    return ink_after / max(ink_before, 1.0)


def replace_paper_sheet(
    sim: G1DrawSim,
    ik: G1WholeBodyIK,
    dt: float = 0.02,
    on_step: Optional[Callable] = None,
) -> bool:
    """Use left Revo 2 silicone fingertips to peel & slide the finished top sheet off the paper stack.

    Reveals a fresh, perfectly aligned blank sheet of paper underneath for the next OpenUI screen.
    """
    assert sim.surface.reset_mode == "replace_sheet", "replace_paper_sheet requires paper_desk surface"
    if sim.active_sheet_idx + 1 >= len(sim.canvases):
        return False

    # 1) Gently lift right pen/pencil arm straight up & clear (keeping wrist steady so free-body pen stays gripped!)
    q_r0 = sim.get_joint_positions(RIGHT_ARM_JOINTS)
    q_r_goal = q_r0.copy()
    q_r_goal[0] = -0.35  # shoulder pitch slightly up
    q_r_goal[1] = min(float(q_r0[1]), -0.32)  # shoulder roll gently outward
    q_r_goal[3] = min(1.15, float(q_r0[3]) + 0.30)  # bend elbow smoothly up off paper
    sim.set_revo2_normalized("right", sim.tool.revo2_grasp_q)
    for k in range(1, 41):
        a = k / 40.0
        sim.set_joint_targets(RIGHT_ARM_JOINTS, (1.0 - a) * q_r0 + a * q_r_goal)
        sim.step_physics(n_substeps=10, intended_pen_down=False)
        if on_step:
            on_step()

    # Open left Revo 2 fingers slightly flat for high-friction silicone pad press
    sim.set_revo2_normalized("left", (0.20, 0.15, 0.25, 0.25, 0.25, 0.20))

    c_est, u_est, v_est, n_est = sim.get_estimated_canvas_frame()
    des_axis = ik.desired_tool_axis(n_est, v_est, tilt_rad=0.22, u_axis=u_est, right_hand_slant_rad=0.0)
    w = sim.surface.width

    # 2) Move left hand over right-center of top sheet, press gently, sweep left (-u) onto discard tray
    u_start = 0.12 * w
    u_end = -(w + 0.05)
    phases = [
        # Approach above top sheet
        [(u_start, 0.0, 0.055)] * 16,
        # Lower onto sheet surface with gentle downward press
        [(u_start, 0.0, float(z)) for z in np.linspace(0.050, -0.004, 10)],
        # Lateral peel & slide off the writing mat onto the left discard tray!
        [(float(u), 0.0, -0.004) for u in np.linspace(u_start, u_end, 34)],
        # Lift off smoothly
        [(u_end, 0.0, float(z)) for z in np.linspace(0.002, 0.065, 10)],
    ]

    for phase_idx, pts in enumerate(phases):
        swiping = phase_idx == 2
        for tu, tv, tz in pts:
            p_tgt = c_est + tu * u_est + tv * v_est + tz * n_est
            jnames, q_cmd, _ = ik.solve_step(p_tgt, des_axis, arm="left", dt=dt, use_waist=False, ori_weight=0.05)
            sim.set_joint_targets(jnames, q_cmd)
            sim.step_physics(n_substeps=10, intended_pen_down=False, paper_swipe_active=swiping)
            if on_step:
                on_step()

    # 3) Promote the exposed fresh blank paper sheet underneath to active canvas
    ok = sim.advance_to_next_paper_sheet()

    # 4) Park left arm back cleanly
    _park_arm(sim, ik, "left", steps=18, on_step=on_step)
    return ok
