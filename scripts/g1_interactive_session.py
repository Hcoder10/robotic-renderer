#!/usr/bin/env python3
"""Interactive Over-Table Hover, Adaptive Conforming Grasp, Stage 3 Touch-Off & Stage 4 RL Drawing Session.

Uses the exact audited SafeG1ArmBridge (gantry-lowcmd: ALL 12 leg motors kp=0 passive damping,
MotionSwitcher high-level locomotion OFF verification, 250 Hz IMU/waist/lowstate watchdog)
and the proven 3-step negative-X behind-torso lift & reverse retract.

Control interface (while hovering safely above the flat whiteboard):
  Write a single line to /tmp/g1_cmd.txt:
    open              -> open thumb first, then all 4 fingers wide
    grip:fist|tripod  -> switch wrist orientation over table (fist = Option B thumb-up vertical grip!)
    grasp             -> adaptive conforming 3-phase grasp (fingers wrap -> thumb opp -> thumb clamp)
    grasp:tripod      -> adaptive tripod pinch (thumb opp -> index/mid wrap -> thumb clamp)
    tighter           -> tighten locked grasp (+0.14 preload on thumb_flex & 4 fingers)
    pickup[:u,v,mm,d] -> RL autonomous pickup of any-size marker off table (default: board center, 12mm, 0deg)
    place[:u,v]       -> RL autonomous gentle tabletop marker place & release
    nudge:dx,dy,dz    -> small pelvis-frame hover shift (each axis clamped to +-0.05 m)
    touchoff          -> Stage 3 single-point 1.2 cm/s feather touch-off + vertical retract
    draw:<task>       -> Stage 4 RL draw (hi, fine, flowchart, robot, rocket, text:<msg>, file:<json>)
    photo             -> save fresh D435i IR snapshot to /tmp/d435_live.jpg
    retract           -> safe reverse behind-torso retract + smooth kp -> 0 exit

Live status is atomically written to /tmp/g1_status.txt.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import signal
import sys
import threading
import time
from typing import Optional, Sequence, Tuple
import numpy as np
import pinocchio as pin
import torch

from g1_draw.corpus.ui_widgets import DrawingTask, plan_drawing_waypoints
from g1_draw.deploy.g1_pc2_pinocchio_runner import (
    DEFAULT_URDF,
    PinocchioG1Kinematics,
    RIGHT_ARM_MOTOR_IDS,
    SafeG1ArmBridge,
    SafetyParams,
    WAIST_MOTOR_IDS,
    _ChatterFreeAdmittance,
    _check_reachability,
    _load_policy_mujoco_free,
    build_task,
    detect_whiteboard_plane_d435,
)
from g1_draw.sim.configs import TOOLS

CMD_FILE = Path("/tmp/g1_cmd.txt")
STATUS_FILE = Path("/tmp/g1_status.txt")
PHOTO_FILE = Path("/tmp/d435_live.jpg")


def write_status(state: str, detail: str = "") -> None:
    tmp = STATUS_FILE.with_suffix(".tmp")
    ts = time.strftime("%H:%M:%S")
    txt = f"{state}\ntime={ts}\n{detail}\n" if detail else f"{state}\ntime={ts}\n"
    tmp.write_text(txt, encoding="utf-8")
    tmp.replace(STATUS_FILE)
    print(f"[STATUS] {state}" + (f" | {detail.replace(chr(10), ' | ')}" if detail else ""), flush=True)


def pop_command() -> Optional[str]:
    if not CMD_FILE.exists():
        return None
    try:
        raw = CMD_FILE.read_text(encoding="utf-8").strip()
        if not raw:
            return None
        CMD_FILE.write_text("", encoding="utf-8")
        return raw.splitlines()[0].strip()
    except Exception:
        return None


def capture_d435_ir(ir_video_idx: int, out_path: Path) -> bool:
    try:
        import cv2

        cap = cv2.VideoCapture(ir_video_idx, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"Y8I "))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
        ok, raw = False, None
        for _ in range(8):
            ok, raw = cap.read()
        cap.release()
        if not ok or raw is None:
            return False
        left_ir = raw.reshape(480, 640, 2)[:, :, 0]
        cv2.imwrite(str(out_path), left_ir)
        return True
    except Exception as exc:
        print(f"[PHOTO] Failed: {exc}", flush=True)
        return False


def main() -> None:
    ap = argparse.ArgumentParser(description="Interactive G1 Over-Table Hover + Adaptive Grasp + RL Pickup + Stage 3/4 Session")
    ap.add_argument("--checkpoint", type=Path, default=Path("outputs/rl_precision_v3/best.pt"))
    ap.add_argument("--pickup-checkpoint", type=Path, default=Path("outputs/rl_pickup_v2/best.pt"))
    ap.add_argument("--grip-mode", choices=["fist", "tripod"], default="fist", help="fist=Option B vertical thumb-up grip, tripod=human pen grip")
    ap.add_argument("--urdf", type=str, default=DEFAULT_URDF)
    ap.add_argument("--tool", choices=["dry_erase", "pen", "pencil"], default="dry_erase")
    ap.add_argument("--board-w", type=float, default=0.22)
    ap.add_argument("--board-h", type=float, default=0.14)
    ap.add_argument("--center-du", type=float, default=0.0, help="Optional in-plane shift along board +u (m, + = right)")
    ap.add_argument("--center-dv", type=float, default=0.0, help="Optional in-plane shift along board +v (m, - = closer)")
    ap.add_argument("--d435-ir-idx", type=int, default=2)
    ap.add_argument("--hover-z", type=float, default=0.105, help="Hover height above flat whiteboard (m)")
    ap.add_argument("--touch-force", type=float, default=2.0)
    ap.add_argument("--vel-limit", type=float, default=0.85)
    ap.add_argument("--keep-grasp", action="store_true", help="Keep current BrainCo hand grasp closed on startup (do not open)")
    ap.add_argument("--idle-timeout", type=float, default=900.0, help="Auto-retract safety timeout (s)")
    args = ap.parse_args()

    if CMD_FILE.exists():
        CMD_FILE.unlink()
    write_status("STARTING", f"Initializing Pinocchio ({args.grip_mode}), RL policies, and gantry-lowcmd bridge")

    torch.set_num_threads(1)
    tool = TOOLS[args.tool]
    safety = SafetyParams(vel_limit_rad_s=args.vel_limit, max_imu_tilt_deg=10.0, max_force_estop_n=11.0)
    kin = PinocchioG1Kinematics(args.urdf, tool)
    kin.set_grip_mode(args.grip_mode)

    ckpt_use = args.checkpoint if args.checkpoint.exists() else Path("outputs/rl_precision_v2/best.pt")
    policy, obs_rms = None, None
    if ckpt_use.exists():
        policy, obs_rms, meta = _load_policy_mujoco_free(ckpt_use)
        print(f"[INIT] Drawing policy loaded: {ckpt_use} (update={meta.get('update')}, score={meta.get('eval_score')})", flush=True)

    pickup_policy, pickup_rms = None, None
    if args.pickup_checkpoint.exists():
        pickup_policy, pickup_rms, pmeta = _load_policy_mujoco_free(args.pickup_checkpoint)
        print(f"[INIT] Pickup RL policy loaded: {args.pickup_checkpoint} (update={pmeta.get('update')}, score={pmeta.get('eval_score')})", flush=True)

    dds = SafeG1ArmBridge(
        domain_id=0,
        iface="eth0",
        safety=safety,
        read_only=False,
        control_mode="gantry-lowcmd",
        require_debug_check=True,
    )
    admittance = _ChatterFreeAdmittance(tool)
    stop_flag = threading.Event()

    def _on_sig(_s, _f):
        print("\n[SAFETY] Signal caught -> safe retract & release!", flush=True)
        stop_flag.set()

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    dt = 1.0 / safety.control_hz
    did_lift = False
    did_retract = False

    # Proven collision-free negative-X behind-torso lift & reverse retract poses
    q_back_down = np.array([0.75, -0.35, -1.10, 1.05, 0.0, 0.0, 0.0], dtype=np.float64)
    q_back_high = np.array([0.60, -1.55, -0.90, 0.65, 0.0, 0.0, 0.0], dtype=np.float64)
    q_high_over = np.array([-0.75, -0.35, 0.0, 0.05, 0.0, 0.25, 0.0], dtype=np.float64)

    q_hold_r = np.zeros(7, dtype=np.float64)
    q_r_cmd = np.zeros(7, dtype=np.float64)

    def _keep_arm_gravity() -> None:
        qb_i, dqb_i, _, _, _, _ = dds.snapshot()
        kin.sync_from_lowstate(qb_i, dqb_i)
        dds.set_right_arm(q_r_cmd, kin.compute_arm_gravity_tau(safety.max_tau_ff_nm))

    def _get_hand_state() -> Tuple[np.ndarray, np.ndarray]:
        with dds._lock:
            hq = dds.hand_q["right"].copy()
            # hand_tactile stores [max(t0,t1)*12, t2*12, t3*12, t4*12, t5*12]
            ht = dds.hand_tactile["right"].copy() / 12.0
        return hq, ht

    def _move_joints_smooth(q_goal: np.ndarray, secs: float, vel_lim: float = 0.55) -> bool:
        nonlocal q_r_cmd
        dds.set_arm_vel_limit(vel_lim)
        qb_s, _, _, _, _, _ = dds.snapshot()
        q_start = qb_s[list(RIGHT_ARM_MOTOR_IDS)].copy()
        steps = max(25, int(round(secs * safety.control_hz)))
        q_int = np.zeros(7, dtype=np.float64)
        for k in range(1, steps + 25):
            if stop_flag.is_set() or dds.safety_tripped.is_set():
                return False
            t0 = time.time()
            a = min(1.0, k / float(steps))
            s = a * a * a * (10.0 + a * (-15.0 + 6.0 * a))
            q_des = (1.0 - s) * q_start + s * q_goal
            qb_i, dqb_i, _, _, _, _ = dds.snapshot()
            kin.sync_from_lowstate(qb_i, dqb_i)
            q_err = q_des - qb_i[list(RIGHT_ARM_MOTOR_IDS)]
            q_int = np.clip(q_int * 0.96 + 0.05 * q_err, -0.18, 0.18)
            q_r_cmd = np.clip(q_des + q_int, kin.r_lower + 0.03, kin.r_upper - 0.03)
            dds.set_right_arm(q_r_cmd, kin.compute_arm_gravity_tau(safety.max_tau_ff_nm))
            if k >= steps and float(np.max(np.abs(q_goal - qb_i[list(RIGHT_ARM_MOTOR_IDS)]))) < 0.12:
                break
            time.sleep(max(0.0, dt - (time.time() - t0)))
        return True

    def _safe_retract_now() -> None:
        nonlocal did_retract
        if not did_lift or did_retract or dds.safety_tripped.is_set():
            return
        did_retract = True
        print("[CLEARANCE] Safe Reverse Retract: high_over -> back_high -> back_down -> hold_r...", flush=True)
        # Clear stop_flag temporarily isn't safe if user pressed Ctrl-C; allow retract only on normal/command exit
        if _move_joints_smooth(q_high_over, secs=2.4, vel_lim=0.60):
            if _move_joints_smooth(q_back_high, secs=3.0, vel_lim=0.60):
                if _move_joints_smooth(q_back_down, secs=3.0, vel_lim=0.60):
                    _move_joints_smooth(q_hold_r, secs=2.4, vel_lim=0.55)

    try:
        qb, dqb, _, _, _, rpy0 = dds.snapshot()
        kin.sync_from_lowstate(qb, dqb)
        print(
            f"[INIT] mode_machine={dds.mode_machine} | IMU rpy={np.round(np.degrees(rpy0),2).tolist()}deg | "
            f"waist={np.round(np.degrees(qb[list(WAIST_MOTOR_IDS)]),2).tolist()}deg | "
            f"hands(L/R)={dds.hand_seen['left']}/{dds.hand_seen['right']}",
            flush=True,
        )

        # Fresh D435i flat whiteboard plane fit
        c_board, u_ax, v_ax, n_ax, rms_mm, tilt_from_vert = detect_whiteboard_plane_d435(
            kin, ir_video_idx=args.d435_ir_idx, u_roi=(280, 460), v_roi=(305, 395)
        )
        if abs(args.center_du) > 1e-6 or abs(args.center_dv) > 1e-6:
            c_board = c_board + args.center_du * u_ax + args.center_dv * v_ax
        c_board_orig = c_board.copy()
        is_horizontal = tilt_from_vert >= 1.05
        kin.set_horizontal_posture(is_horizontal)
        des_axis = kin.desired_tool_axis(
            n_ax, v_ax, tool.preferred_tilt_rad, u_axis=u_ax, surf_tilt_from_vert_rad=tilt_from_vert
        )
        ok_reach, max_ik_mm = _check_reachability(
            kin, c_board, u_ax, v_ax, n_ax, des_axis, args.board_w, args.board_h, safety
        )
        print(
            f"[D435i] Flat board RMS={rms_mm:.2f}mm tilt={np.degrees(tilt_from_vert):.1f}deg "
            f"c={np.round(c_board,3).tolist()} | IK={'PASS' if ok_reach else 'FAIL'} ({max_ik_mm:.2f}mm)",
            flush=True,
        )
        if not ok_reach:
            write_status("ABORT_UNREACHABLE", f"center={np.round(c_board,3).tolist()} max_ik={max_ik_mm:.2f}mm")
            return

        def _move_tip_smooth(p_goal: np.ndarray, max_ticks: int, vel_lim: float, tol_m: float = 0.012) -> Tuple[bool, float]:
            nonlocal q_r_cmd
            dds.set_arm_vel_limit(vel_lim)
            last_err = 9.9
            e_int = np.zeros(3, dtype=np.float64)
            for k in range(max_ticks):
                if stop_flag.is_set() or dds.safety_tripped.is_set():
                    return False, last_err
                t0 = time.time()
                qb_i, dqb_i, _, _, _, _ = dds.snapshot()
                kin.sync_from_lowstate(qb_i, dqb_i)
                tip_act, _ = kin.get_right_tip_pose()
                e_vec = p_goal - tip_act
                last_err = float(np.linalg.norm(e_vec))
                e_int = np.clip(e_int * 0.96 + 0.06 * e_vec, -0.045, 0.045)
                p_ik = p_goal + e_int
                ori_w = 0.08 if is_horizontal else 0.09
                q_r_cmd, _ = kin.solve_right_arm_ik(
                    p_ik, des_axis, q_r_cmd, dt=dt, ori_weight=ori_w, vel_limit=vel_lim, u_ax=u_ax, v_ax=v_ax, n_ax=n_ax
                )
                dds.set_right_arm(q_r_cmd, kin.compute_arm_gravity_tau(safety.max_tau_ff_nm))
                if k >= 25 and last_err < tol_m:
                    return True, last_err
                time.sleep(max(0.0, dt - (time.time() - t0)))
            return (last_err <= safety.max_approach_err_m), last_err

        def _open_hand_clean() -> np.ndarray:
            hq_cur, _ = _get_hand_state()
            # Release thumb FIRST so it never snags on index finger, then open all 4 fingers wide
            step1 = hq_cur.copy()
            step1[0] = 0.0
            for _ in range(10):
                dds.send_hand("right", step1, dq=0.65)
                _keep_arm_gravity()
                time.sleep(0.04)
            step2 = step1.copy()
            step2[1] = 0.0
            for _ in range(10):
                dds.send_hand("right", step2, dq=0.65)
                _keep_arm_gravity()
                time.sleep(0.04)
            open_q = np.zeros(6, dtype=np.float64)
            for _ in range(15):
                dds.send_hand("right", open_q, dq=0.65)
                _keep_arm_gravity()
                time.sleep(0.04)
            hq_now, _ = _get_hand_state()
            return hq_now

        def _adaptive_grasp(tripod: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            """Conforming closed-loop adaptive grasp around wherever the user positioned the marker!"""
            hq_cur, _ = _get_hand_state()
            if float(np.max(hq_cur)) > 0.12:
                hq_open = _open_hand_clean()
            else:
                hq_open = hq_cur
            print(f"[GRASP] Starting adaptive {'tripod ' if tripod else ''}grasp from q={np.round(hq_open,2).tolist()}", flush=True)

            cmd = np.zeros(6, dtype=np.float64)

            if tripod:
                # Optional tripod mode: rotate thumb into opposition first (still extended), then wrap fingers, then clamp thumb
                for val in np.linspace(0.0, 0.78, 12):
                    if stop_flag.is_set() or dds.safety_tripped.is_set():
                        break
                    cmd[1] = float(val)
                    dds.send_hand("right", cmd, dq=0.60)
                    _keep_arm_gravity()
                    time.sleep(0.05)

            # Phase A: Independent conforming wrap of fingers 2, 3, 4, 5 (index, middle, ring, pinky)
            locked = [False] * 6
            stall_ticks = [0] * 6
            contact_q = np.zeros(6, dtype=np.float64)

            for step in range(30):
                if stop_flag.is_set() or dds.safety_tripped.is_set():
                    break
                hq, ht = _get_hand_state()
                all_done = True
                for fi in (2, 3, 4, 5):
                    if locked[fi]:
                        continue
                    all_done = False
                    # Check stall or contact torque once finger has curled past initial free-air travel
                    tau_f = float(ht[fi - 1])
                    lag_f = float(cmd[fi] - hq[fi])
                    if hq[fi] >= 0.20 and (lag_f > 0.14 or tau_f > 0.18):
                        stall_ticks[fi] += 1
                    else:
                        stall_ticks[fi] = 0
                    if stall_ticks[fi] >= 2:
                        # Lock with firm +0.28 clamping preload right on the marker!
                        contact_q[fi] = hq[fi]
                        cmd[fi] = float(min(1.0, hq[fi] + 0.28))
                        locked[fi] = True
                        print(f"  [GRASP] finger {fi} contacted at q={hq[fi]:.2f} (tau={tau_f:.2f}A) -> preload {cmd[fi]:.2f}", flush=True)
                    else:
                        cmd[fi] = float(min(1.0, cmd[fi] + 0.04))
                        if cmd[fi] >= 0.999 and step >= 25:
                            contact_q[fi] = hq[fi]
                            locked[fi] = True
                dds.send_hand("right", cmd, dq=0.60)
                _keep_arm_gravity()
                time.sleep(0.07)
                if all_done:
                    break

            # Settle wrapped fingers briefly
            for _ in range(6):
                dds.send_hand("right", cmd, dq=0.65)
                _keep_arm_gravity()
                time.sleep(0.05)

            # Phase B: Adaptive thumb opposition sweep across the marker (if not already positioned in tripod mode)
            if not tripod:
                cmd[0] = 0.08
                stall_opp = 0
                for step in range(22):
                    if stop_flag.is_set() or dds.safety_tripped.is_set():
                        break
                    hq, ht = _get_hand_state()
                    tau_t = float(ht[0])
                    lag_opp = float(cmd[1] - hq[1])
                    if hq[1] >= 0.30 and (lag_opp > 0.15 or tau_t > 0.22):
                        stall_opp += 1
                    else:
                        stall_opp = 0
                    if stall_opp >= 2:
                        cmd[1] = float(min(0.98, hq[1] + 0.18))
                        print(f"  [GRASP] thumb_opp contacted at q={hq[1]:.2f} (tau={tau_t:.2f}A) -> lock {cmd[1]:.2f}", flush=True)
                        break
                    cmd[1] = float(min(0.95, cmd[1] + 0.05))
                    dds.send_hand("right", cmd, dq=0.60)
                    _keep_arm_gravity()
                    time.sleep(0.06)
                    if cmd[1] >= 0.949 and step >= 18:
                        break

            # Phase C: Adaptive thumb flexion clamp down onto marker/index
            stall_flex = 0
            for step in range(28):
                if stop_flag.is_set() or dds.safety_tripped.is_set():
                    break
                hq, ht = _get_hand_state()
                tau_t = float(ht[0])
                lag_fl = float(cmd[0] - hq[0])
                if hq[0] >= 0.18 and (lag_fl > 0.14 or tau_t > 0.18):
                    stall_flex += 1
                else:
                    stall_flex = 0
                if stall_flex >= 2:
                    cmd[0] = float(min(1.0, hq[0] + 0.30))
                    print(f"  [GRASP] thumb_flex contacted at q={hq[0]:.2f} (tau={tau_t:.2f}A) -> clamp {cmd[0]:.2f}", flush=True)
                    break
                cmd[0] = float(min(1.0, cmd[0] + 0.04))
                dds.send_hand("right", cmd, dq=0.60)
                _keep_arm_gravity()
                time.sleep(0.07)
                if cmd[0] >= 0.999 and step >= 23:
                    break

            # Firm settling clamp
            for _ in range(10):
                dds.send_hand("right", cmd, dq=0.70)
                _keep_arm_gravity()
                time.sleep(0.05)

            hq_final, ht_final = _get_hand_state()
            return cmd.copy(), hq_final, ht_final

        # ==================== ENGAGE & SAFE BEHIND-TORSO LIFT ====================
        write_status("ENGAGING", "Ramping gantry-lowcmd waist + arms smoothly (ALL 12 legs kp=0 damped)")
        if not dds.engage():
            write_status("ABORT_WATCHDOG", dds.safety_reason)
            return

        qb0, dqb0, _, _, _, _ = dds.snapshot()
        kin.sync_from_lowstate(qb0, dqb0)
        q_hold_r = qb0[list(RIGHT_ARM_MOTOR_IDS)].copy()
        q_r_cmd = q_hold_r.copy()
        dds.set_right_arm(q_hold_r, kin.compute_arm_gravity_tau(safety.max_tau_ff_nm))

        write_status("LIFTING_OVER_TABLE", "Executing proven 3-step negative-X behind-torso lift")
        if is_horizontal:
            did_lift = True
            if not _move_joints_smooth(q_back_down, secs=2.4, vel_lim=0.55):
                write_status("ABORT_LIFT", dds.safety_reason or "Interrupted during step 1")
                return
            if not _move_joints_smooth(q_back_high, secs=3.2, vel_lim=0.60):
                write_status("ABORT_LIFT", dds.safety_reason or "Interrupted during step 2")
                return
            if not _move_joints_smooth(q_high_over, secs=3.2, vel_lim=0.60):
                write_status("ABORT_LIFT", dds.safety_reason or "Interrupted during step 3")
                return

        p_ready = c_board_orig + args.hover_z * n_ax
        p_ready = np.clip(p_ready, [safety.x_min, safety.y_min, safety.z_min + 0.02], [safety.x_max, safety.y_max, safety.z_max])
        ok_app, app_err = _move_tip_smooth(p_ready, max_ticks=220, vel_lim=0.55, tol_m=0.015)
        if not ok_app:
            write_status("ABORT_APPROACH", f"err={app_err*1000:.1f}mm")
            _safe_retract_now()
            return

        # Open hand cleanly above the table unless --keep-grasp preserves an already-clamped marker!
        if args.keep_grasp:
            hq_now, _ = _get_hand_state()
            locked_grasp_q: Optional[np.ndarray] = np.array(
                [1.0, max(0.95, float(hq_now[1])), 0.96, 0.96, 0.96, 0.96], dtype=np.float64
            )
            dds.send_hand("right", locked_grasp_q, dq=0.50)
            hq_open = hq_now
        else:
            hq_open = _open_hand_clean()
            locked_grasp_q = None
        qb_r, dqb_r, _, _, _, _ = dds.snapshot()
        kin.sync_from_lowstate(qb_r, dqb_r)
        tip_now, _ = kin.get_right_tip_pose()

        touchoff_done = False
        rt_air = np.zeros(5, dtype=np.float64)
        last_activity_t = time.time()

        write_status(
            "READY_OVER_TABLE_OPEN",
            f"tip={np.round(tip_now,3).tolist()}\nc_board={np.round(c_board,3).tolist()}\n"
            f"rms_mm={rms_mm:.2f}\nhand_q={np.round(hq_open,2).tolist()}",
        )

        # ==================== INTERACTIVE COMMAND LOOP ====================
        tick = 0
        while not stop_flag.is_set() and not dds.safety_tripped.is_set():
            t_loop = time.time()
            if (t_loop - last_activity_t) > args.idle_timeout:
                print(f"[SAFETY] Idle timeout ({args.idle_timeout:.0f}s) -> safe retract!", flush=True)
                break

            _keep_arm_gravity()
            if locked_grasp_q is not None and tick % 5 == 0:
                dds.send_hand("right", locked_grasp_q, dq=0.50)
            tick += 1

            cmd = pop_command()
            if cmd:
                last_activity_t = time.time()
                print(f"\n[CMD] Received: '{cmd}'", flush=True)

                if cmd in ("retract", "quit", "exit"):
                    write_status("RETRACTING", "Safe reverse behind-torso retract")
                    break

                elif cmd == "open":
                    locked_grasp_q = None
                    touchoff_done = False
                    hq = _open_hand_clean()
                    write_status("DONE_OPEN", f"hand_q={np.round(hq,2).tolist()}")

                elif cmd in ("grip:fist", "grip:tripod"):
                    new_mode = cmd.split(":", 1)[1]
                    write_status("SWITCHING_GRIP", f"Rolling right wrist smoothly to '{new_mode}' over table...")
                    kin.set_grip_mode(new_mode)
                    kin.set_horizontal_posture(is_horizontal)
                    des_axis = kin.desired_tool_axis(
                        n_ax, v_ax, tool.preferred_tilt_rad, u_axis=u_ax, surf_tilt_from_vert_rad=tilt_from_vert
                    )
                    touchoff_done = False
                    p_ready = np.clip(
                        c_board_orig + args.hover_z * n_ax,
                        [safety.x_min, safety.y_min, safety.z_min + 0.02],
                        [safety.x_max, safety.y_max, safety.z_max],
                    )
                    ok_g, err_g = _move_tip_smooth(p_ready, max_ticks=160, vel_lim=0.45, tol_m=0.015)
                    qb_g, dqb_g, _, _, _, _ = dds.snapshot()
                    kin.sync_from_lowstate(qb_g, dqb_g)
                    tip_g, _ = kin.get_right_tip_pose()
                    write_status("DONE_GRIP_MODE", f"mode={new_mode}\nok={ok_g}\nerr_mm={err_g*1000:.1f}\ntip={np.round(tip_g,3).tolist()}")

                elif cmd == "pickup" or cmd.startswith("pickup:") or cmd == "place" or cmd.startswith("place:"):
                    # Autonomous RL Pick-Up / Place of any-size marker (9.6-19.6mm) on the tabletop!
                    is_place = cmd.startswith("place")
                    spec = cmd.split(":", 1)[1].strip() if ":" in cmd else ""
                    parts = [p.strip() for p in spec.split(",") if p.strip()] if spec else []
                    u_m = float(parts[0]) if len(parts) >= 1 else 0.0
                    v_m = float(parts[1]) if len(parts) >= 2 else 0.0
                    diam_mm = float(parts[2]) if len(parts) >= 3 else 12.0
                    yaw_deg = float(parts[3]) if len(parts) >= 4 else 0.0
                    r_est = float(np.clip(diam_mm / 2000.0, 0.0048, 0.0098))
                    mk_yaw = float(np.deg2rad(yaw_deg))
                    p_mk_pel = c_board_orig + u_m * u_ax + v_m * v_ax + r_est * n_ax
                    tbl_z = float(c_board_orig[2])

                    write_status(
                        "PLACING" if is_place else "PICKING_UP",
                        f"u={u_m:+.3f} v={v_m:+.3f} OD={diam_mm:.1f}mm yaw={yaw_deg:+.0f}d rl={pickup_policy is not None}",
                    )
                    # Build exact right_pickup_site transform in right_wrist_yaw_link (matches pickup_env.py CAD!)
                    ax_app = np.array([0.66, 0.0, 0.75], dtype=np.float64)
                    ax_app /= np.linalg.norm(ax_app)
                    ax_rad = np.array([0.0, 1.0, 0.0], dtype=np.float64)
                    R_pick_wrist = kin._R_mount @ np.column_stack([ax_app, ax_rad, np.cross(ax_app, ax_rad)])
                    p_pick_wrist = kin._p_mount + kin._R_mount @ np.array([0.052, 0.012, 0.064], dtype=np.float64)

                    def _des_pick_R(yaw_r: float, palm_dn: float, d_ori: np.ndarray) -> np.ndarray:
                        cy, sy = float(np.cos(yaw_r)), float(np.sin(yaw_r))
                        xd = np.array([0.0, 0.0, -1.0])
                        yd = np.array([-sy, cy, 0.0])
                        yu = np.array([0.0, 0.0, 1.0])
                        xu = np.array([0.72, 0.69, 0.0]); xu /= np.linalg.norm(xu)
                        b = float(np.clip(palm_dn, 0.0, 1.0))
                        xa = b * xd + (1 - b) * xu; xa /= max(np.linalg.norm(xa), 1e-8)
                        ya = b * yd + (1 - b) * yu; ya = ya - np.dot(ya, xa) * xa; ya /= max(np.linalg.norm(ya), 1e-8)
                        R = np.column_stack([xa, ya, np.cross(xa, ya)])
                        if float(np.linalg.norm(d_ori)) > 1e-5:
                            rx, ry, rz = d_ori
                            Rx = np.array([[1,0,0],[0,np.cos(rx),-np.sin(rx)],[0,np.sin(rx),np.cos(rx)]])
                            Ry = np.array([[np.cos(ry),0,np.sin(ry)],[0,1,0],[-np.sin(ry),0,np.cos(ry)]])
                            Rz = np.array([[np.cos(rz),-np.sin(rz),0],[np.sin(rz),np.cos(rz),0],[0,0,1]])
                            R = R @ Rz @ Ry @ Rx
                        return R

                    def _solve_6d_pickup_ik(p_tgt: np.ndarray, R_tgt: np.ndarray, q_seed: np.ndarray, dt_ik: float, vlim: float) -> np.ndarray:
                        qw = kin.q.copy()
                        qc = q_seed.copy()
                        for k_i, qi in enumerate(kin.r_arm_q_idx):
                            qw[qi] = qc[k_i]
                        for _ in range(6):
                            pin.forwardKinematics(kin.model, kin.data, qw)
                            pin.updateFramePlacements(kin.model, kin.data)
                            oMf = kin.data.oMf[kin.r_wrist_fid]
                            Rw, pw = oMf.rotation, oMf.translation
                            rv = Rw @ p_pick_wrist
                            pc = pw + rv
                            Rc = Rw @ R_pick_wrist
                            ep = p_tgt - pc
                            en = float(np.linalg.norm(ep))
                            if en > 0.07:
                                ep *= 0.07 / en
                            eo = 0.5 * (np.cross(Rc[:, 0], R_tgt[:, 0]) + np.cross(Rc[:, 1], R_tgt[:, 1]) + np.cross(Rc[:, 2], R_tgt[:, 2]))
                            J6 = pin.computeFrameJacobian(kin.model, kin.data, qw, kin.r_wrist_fid, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
                            Jp = J6[:3, kin.r_arm_v_idx] - np.cross(rv[:, None], J6[3:, kin.r_arm_v_idx], axis=0)
                            Jr = J6[3:, kin.r_arm_v_idx]
                            J = np.vstack([Jp, 0.14 * Jr])
                            err = np.concatenate([ep, 0.14 * eo])
                            A = J.T @ J + (0.016 ** 2) * np.eye(7)
                            dq = np.linalg.solve(A, J.T @ err) + 0.06 * ((np.eye(7) - np.linalg.solve(A, J.T @ J)) @ (kin.q_r_nom - qc))
                            mx = float(np.max(np.abs(dq)))
                            if mx > 0.20:
                                dq *= 0.20 / mx
                            qc = np.clip(qc + dq, kin.r_lower + 0.02, kin.r_upper - 0.02)
                            for k_i, qi in enumerate(kin.r_arm_q_idx):
                                qw[qi] = qc[k_i]
                        mdq = vlim * dt_ik
                        return np.clip(q_seed + np.clip(qc - q_seed, -mdq, mdq), kin.r_lower + 0.02, kin.r_upper - 0.02)

                    thinness = float(np.clip((0.0095 - r_est) / (0.0095 - 0.0048), 0.0, 1.0))
                    q_cf = 0.72 + 0.07 * thinness
                    q_ct = 0.90 + 0.10 * thinness
                    q_op = 0.92 + 0.08 * thinness
                    q_pre_t, q_pre_f = 0.32, 0.30
                    z_g = tbl_z + r_est + (0.022 - 0.017 * thinness)
                    xb = -0.020 + 0.014 * thinness
                    mx_c = float(p_mk_pel[0]) + np.cos(mk_yaw) * xb
                    my_c = float(p_mk_pel[1]) + np.sin(mk_yaw) * xb
                    Rz_mk = np.array([[np.cos(mk_yaw), -np.sin(mk_yaw), 0], [np.sin(mk_yaw), np.cos(mk_yaw), 0], [0, 0, 1]])
                    Rz_inv = Rz_mk.T

                    dt_pk = 0.04  # 25 Hz matching pickup_env.py!
                    dds.set_arm_vel_limit(0.55)
                    prev_a = np.zeros(10, dtype=np.float64)
                    a_sm = np.zeros(10, dtype=np.float64)
                    last_qh = np.array([q_ct, q_op, q_cf, q_cf, q_cf, q_cf], dtype=np.float64)

                    if not is_place:
                        phase_seq = [(0, 24), (1, 40), (2, 38)]
                    else:
                        phase_seq = [(3, 46)]

                    for ph, n_st in phase_seq:
                        for si in range(n_st):
                            if stop_flag.is_set() or dds.safety_tripped.is_set():
                                break
                            t0_p = time.time()
                            fr = si / max(n_st, 1)
                            ss = fr * fr * (3.0 - 2.0 * fr)
                            if ph == 0:
                                p_ref = np.array([mx_c, my_c, tbl_z + 0.115 * (1 - ss) + (z_g + 0.028) * ss])
                                rb = 1.0
                                qh_ref = np.array([q_pre_t, q_op, q_pre_f, q_pre_f, q_pre_f, q_pre_f])
                            elif ph == 1:
                                adn = min(1.0, fr / 0.35)
                                p_ref = np.array([mx_c, my_c, (z_g + 0.028) * (1 - adn) + z_g * adn])
                                rb = 1.0
                                ac = float(np.clip((fr - 0.30) / 0.45, 0.0, 1.0))
                                qh_ref = np.array([q_pre_t + ac * (q_ct - q_pre_t), q_op] + [q_pre_f + ac * (q_cf - q_pre_f)] * 4)
                            elif ph == 2:
                                p_ref = np.array([mx_c, my_c, z_g * (1 - ss) + (tbl_z + 0.138) * ss])
                                rb = 1.0 - 0.72 * float(np.clip((fr - 0.38) / 0.62, 0.0, 1.0))
                                qh_ref = np.array([q_ct, q_op, q_cf, q_cf, q_cf, q_cf])
                            else:
                                if fr < 0.30:
                                    a_s = (fr / 0.30) ** 2 * (3 - 2 * (fr / 0.30))
                                    p_ref = np.array([mx_c, my_c, tbl_z + 0.138])
                                    rb = 0.28 + 0.72 * a_s
                                    qh_ref = locked_grasp_q if locked_grasp_q is not None else last_qh
                                elif fr < 0.58:
                                    a_l = (fr - 0.30) / 0.28; a_s = a_l * a_l * (3 - 2 * a_l)
                                    p_ref = np.array([mx_c, my_c, (tbl_z + 0.138) * (1 - a_s) + (z_g + 0.010) * a_s])
                                    rb = 1.0
                                    qh_ref = locked_grasp_q if locked_grasp_q is not None else last_qh
                                elif fr < 0.66:
                                    p_ref = np.array([mx_c, my_c, z_g + 0.010]); rb = 1.0
                                    qh_ref = locked_grasp_q if locked_grasp_q is not None else last_qh
                                elif fr < 0.82:
                                    a_l = (fr - 0.66) / 0.16; a_f = float(np.clip((a_l - 0.25) / 0.75, 0.0, 1.0))
                                    p_ref = np.array([mx_c, my_c, z_g + 0.012]); rb = 1.0
                                    base_h = locked_grasp_q if locked_grasp_q is not None else last_qh
                                    qh_ref = np.array([base_h[0] * (1 - a_l) + 0.10 * a_l, base_h[1] - 0.10 * a_l] + [base_h[2] * (1 - a_f) + 0.20 * a_f] * 4)
                                else:
                                    a_l = (fr - 0.82) / 0.18
                                    p_ref = np.array([mx_c, my_c, (z_g + 0.012) * (1 - a_l) + (tbl_z + 0.120) * a_l]); rb = 1.0
                                    qh_ref = np.array([0.10, 0.80, 0.20, 0.20, 0.20, 0.20])

                            qb_p, dqb_p, tb_p, _, rt_p, _ = dds.snapshot()
                            kin.sync_from_lowstate(qb_p, dqb_p)
                            oMf = kin.data.oMf[kin.r_wrist_fid]
                            p_hand_cur = oMf.translation + oMf.rotation @ p_pick_wrist
                            R_hand_cur = oMf.rotation @ R_pick_wrist
                            R_des0 = _des_pick_R(mk_yaw, rb, np.zeros(3))

                            if pickup_policy is not None and pickup_rms is not None:
                                hq_p, ht_p = _get_hand_state()
                                rel_mk = Rz_inv @ (p_hand_cur - p_mk_pel)
                                rel_rf = Rz_inv @ (p_hand_cur - p_ref)
                                oe = 0.5 * (np.cross(R_hand_cur[:, 0], R_des0[:, 0]) + np.cross(R_hand_cur[:, 1], R_des0[:, 1]) + np.cross(R_hand_cur[:, 2], R_des0[:, 2]))
                                qa_p = qb_p[list(RIGHT_ARM_MOTOR_IDS)]
                                dqa_p = np.clip(dqb_p[list(RIGHT_ARM_MOTOR_IDS)] * 0.4, -3.0, 3.0)
                                f_w_p = kin.estimate_tip_wrench(qb_p, dqb_p, tb_p)
                                fn_tbl = float(max(0.0, np.dot(f_w_p, n_ax)))
                                f_grip = float(np.sum(ht_p) * 12.0)
                                w_obs = np.clip([f_grip / 10.0, fn_tbl / 10.0, float(ht_p[0] > 0.06 and np.max(ht_p[1:]) > 0.06)], 0.0, 3.0)
                                ph_oh = np.zeros(4); ph_oh[ph] = 1.0
                                r_n = (r_est - 0.0073) / 0.0025
                                obs_pk = np.concatenate([
                                    np.clip(rel_mk * 8.0, -3, 3), np.clip(rel_rf * 12.0, -3, 3), np.clip(oe * 2.0, -3, 3),
                                    hq_p, np.clip(ht_p * 12.0 / 12.0, 0, 3), qa_p, dqa_p, w_obs, ph_oh, [fr, r_n], prev_a,
                                ]).astype(np.float32)
                                raw_a = np.clip(pickup_policy.act_deterministic(torch.as_tensor(pickup_rms.normalize(obs_pk)).unsqueeze(0)).squeeze(0).numpy(), -1.0, 1.0)
                            else:
                                raw_a = np.zeros(10, dtype=np.float64)

                            a_sm = 0.45 * raw_a + 0.55 * a_sm
                            prev_a = raw_a.copy()
                            d_loc = np.array([a_sm[0] * 0.028, a_sm[1] * 0.032, a_sm[2] * 0.026])
                            p_t = p_ref + Rz_mk @ d_loc
                            # HARD REAL-TABLETOP FLOOR GUARD (+8 mm above whiteboard!)
                            p_t[2] = max(p_t[2], tbl_z + 0.008)
                            p_t = np.clip(p_t, [safety.x_min, safety.y_min, safety.z_min], [safety.x_max, safety.y_max, safety.z_max])
                            R_t = _des_pick_R(mk_yaw, rb, a_sm[3:6] * 0.26)
                            q_r_cmd = _solve_6d_pickup_ik(p_t, R_t, q_r_cmd, dt_ik=dt_pk, vlim=0.55)
                            dds.set_right_arm(q_r_cmd, kin.compute_arm_gravity_tau(safety.max_tau_ff_nm))

                            df = a_sm[6:10] * 0.45
                            qh_c = np.clip(qh_ref + np.array([df[0], 0.35 * df[1], df[2], df[2], df[3], df[3]]), 0.0, 1.0)
                            if ph in (1, 2):
                                qh_c[1] = max(qh_c[1], 0.78)
                            last_qh = qh_c.copy()
                            dds.send_hand("right", qh_c, dq=0.60)
                            time.sleep(max(0.0, dt_pk - (time.time() - t0_p)))

                    if not is_place:
                        locked_grasp_q = last_qh.copy()
                        kin.set_grip_mode("fist")
                        kin.set_horizontal_posture(is_horizontal)
                        des_axis = kin.desired_tool_axis(
                            n_ax, v_ax, tool.preferred_tilt_rad, u_axis=u_ax, surf_tilt_from_vert_rad=tilt_from_vert
                        )
                        touchoff_done = False
                        hq_f, ht_f = _get_hand_state()
                        write_status("DONE_PICKUP", f"grip_mode=fist\ncmd_q={np.round(locked_grasp_q,2).tolist()}\nact_q={np.round(hq_f,2).tolist()}\ntau_A={np.round(ht_f,2).tolist()}")
                    else:
                        locked_grasp_q = None
                        touchoff_done = False
                        hq_f, _ = _get_hand_state()
                        write_status("DONE_PLACE", f"hand_q={np.round(hq_f,2).tolist()}")

                elif cmd in ("grasp", "grasp:tripod"):
                    write_status("GRASPING", f"Running adaptive {'tripod ' if cmd == 'grasp:tripod' else ''}grasp...")
                    cmd_q, hq_f, ht_f = _adaptive_grasp(tripod=(cmd == "grasp:tripod"))
                    locked_grasp_q = cmd_q
                    touchoff_done = False
                    write_status(
                        "DONE_GRASP",
                        f"cmd_q={np.round(cmd_q,2).tolist()}\n"
                        f"act_q={np.round(hq_f,2).tolist()}\n"
                        f"tau_A={np.round(ht_f,2).tolist()}",
                    )

                elif cmd == "tighter":
                    if locked_grasp_q is None:
                        hq_c, _ = _get_hand_state()
                        locked_grasp_q = hq_c.copy()
                    for idx in (0, 2, 3, 4, 5):
                        locked_grasp_q[idx] = float(min(1.0, locked_grasp_q[idx] + 0.14))
                    for _ in range(12):
                        dds.send_hand("right", locked_grasp_q, dq=0.75)
                        _keep_arm_gravity()
                        time.sleep(0.05)
                    hq_f, ht_f = _get_hand_state()
                    write_status(
                        "DONE_TIGHTER",
                        f"cmd_q={np.round(locked_grasp_q,2).tolist()}\n"
                        f"act_q={np.round(hq_f,2).tolist()}\n"
                        f"tau_A={np.round(ht_f,2).tolist()}",
                    )

                elif cmd.startswith("nudge:"):
                    try:
                        dx, dy, dz = [float(v) for v in cmd.split(":", 1)[1].split(",")]
                        delta = np.clip([dx, dy, dz], -0.05, 0.05)
                        p_ready = np.clip(
                            p_ready + delta,
                            [safety.x_min, safety.y_min, safety.z_min + 0.02],
                            [safety.x_max, safety.y_max, safety.z_max],
                        )
                        ok_n, err_n = _move_tip_smooth(p_ready, max_ticks=120, vel_lim=0.45, tol_m=0.012)
                        qb_n, dqb_n, _, _, _, _ = dds.snapshot()
                        kin.sync_from_lowstate(qb_n, dqb_n)
                        tip_n, _ = kin.get_right_tip_pose()
                        write_status("DONE_NUDGE", f"ok={ok_n} err_mm={err_n*1000:.1f} tip={np.round(tip_n,3).tolist()}")
                    except Exception as exc:
                        write_status("ERR_NUDGE", str(exc))

                elif cmd == "photo":
                    ok_p = capture_d435_ir(args.d435_ir_idx, PHOTO_FILE)
                    write_status("DONE_PHOTO", f"ok={ok_p} path={PHOTO_FILE}")

                elif cmd == "touchoff":
                    write_status("TOUCHING_OFF", "Stage 3 feather touch-off at 1.2 cm/s...")
                    # Move cleanly to +7.5cm above D435i board plane, settle dead still, then tare!
                    p_ready_cal = np.clip(
                        c_board_orig + 0.075 * n_ax,
                        [safety.x_min, safety.y_min, safety.z_min + 0.02],
                        [safety.x_max, safety.y_max, safety.z_max],
                    )
                    _move_tip_smooth(p_ready_cal, max_ticks=140, vel_lim=0.45, tol_m=0.010)
                    for _ in range(25):
                        _keep_arm_gravity()
                        if locked_grasp_q is not None:
                            dds.send_hand("right", locked_grasp_q, dq=0.50)
                        time.sleep(0.025)

                    qb, dqb, tb, _, rt_air, _ = dds.snapshot()
                    kin.tare_air_torque(qb, dqb, tb)
                    tip_ready, _ = kin.get_right_tip_pose()
                    lag0_n = float(np.dot(tip_ready - p_ready_cal, n_ax))

                    p_probe = tip_ready.copy()
                    f_filt = 0.0
                    f_mag_filt = 0.0
                    touched = False
                    probe_i = 0
                    hit_streak = 0
                    re_tared = False
                    travel_m = 0.0
                    dds.set_arm_vel_limit(0.50)

                    while travel_m < 0.135 and not stop_flag.is_set() and not dds.safety_tripped.is_set():
                        t0 = time.time()
                        step_m = 0.012 * dt
                        p_probe = p_probe - step_m * n_ax
                        travel_m += step_m
                        qb, dqb, tb, _, rt, _ = dds.snapshot()
                        f_w = kin.estimate_tip_wrench(qb, dqb, tb)
                        tip_now, _ = kin.get_right_tip_pose()
                        z_above_d435 = float(np.dot(tip_now - c_board_orig, n_ax))
                        # Re-tare steady downward motion stiction once gliding smoothly in mid-air (>+5.2cm above board)
                        if (not re_tared) and travel_m >= 0.012 and z_above_d435 > 0.052:
                            kin.tare_air_torque(qb, dqb, tb)
                            lag0_n = float(np.dot(tip_now - p_probe, n_ax))
                            f_filt = 0.0
                            f_mag_filt = 0.0
                            re_tared = True
                            print(f"  [PROBE] Dynamic motion re-tare at z_d435={z_above_d435*100:+.1f}cm (lag0={lag0_n*1000:+.1f}mm)", flush=True)
                        f_n = float(max(0.0, np.dot(f_w, n_ax)))
                        f_mag = float(np.linalg.norm(f_w))
                        f_filt = 0.40 * f_n + 0.60 * f_filt
                        f_mag_filt = 0.40 * f_mag + 0.60 * f_mag_filt
                        lag_n = float(np.dot(tip_now - p_probe, n_ax) - lag0_n)
                        t_del = float(np.linalg.norm(rt - rt_air))
                        q_r_cmd, _ = kin.solve_right_arm_ik(
                            p_probe, des_axis, q_r_cmd, dt=dt, ori_weight=0.08, vel_limit=0.50, u_ax=u_ax, v_ax=v_ax, n_ax=n_ax
                        )
                        dds.set_right_arm(q_r_cmd, kin.compute_arm_gravity_tau(safety.max_tau_ff_nm))
                        if locked_grasp_q is not None and probe_i % 4 == 0:
                            dds.send_hand("right", locked_grasp_q, dq=0.50)
                        if probe_i % 15 == 0:
                            print(
                                f"  [PROBE] dist={travel_m*100:4.1f}cm z_d435={z_above_d435*100:+4.1f}cm "
                                f"Fn={f_filt:.2f}N Fmag={f_mag_filt:.2f}N lag={lag_n*1000:+.1f}mm",
                                flush=True,
                            )
                        probe_i += 1
                        # Emergency hard stop at ANY height (>7.5N or >18mm physical stop);
                        # Feather whiteboard contact stop within physical board window (<=+3.5cm above D435i plane):
                        # Require real physical deflection (lag_n) OR strong normal force + deflection so motor stiction never false-triggers!
                        hard_hit = (probe_i >= 15) and (f_filt >= 7.5 or lag_n >= 0.018)
                        soft_hit = (z_above_d435 <= 0.035) and (
                            lag_n >= 0.008
                            or (f_filt >= args.touch_force and lag_n >= 0.003)
                            or f_filt >= 4.2
                            or t_del >= 6.0
                        )
                        hit_streak = (hit_streak + 1) if (hard_hit or soft_hit) else 0
                        if hard_hit or hit_streak >= 3:
                            dn_shift = float(np.dot(tip_now - c_board_orig, n_ax))
                            c_board = c_board_orig + dn_shift * n_ax
                            touched = True
                            touchoff_done = True
                            break
                        time.sleep(max(0.0, dt - (time.time() - t0)))

                    p_hover_post = np.clip(
                        c_board + 0.085 * n_ax,
                        [safety.x_min, safety.y_min, safety.z_min + 0.02],
                        [safety.x_max, safety.y_max, safety.z_max],
                    )
                    _move_tip_smooth(p_hover_post, max_ticks=90, vel_lim=0.55, tol_m=0.014)
                    if touched:
                        write_status(
                            "DONE_TOUCHOFF",
                            f"shift_mm={dn_shift*1000:+.1f}\nc_board={np.round(c_board,3).tolist()}\n"
                            f"Fn={f_filt:.2f}N\nFmag={f_mag_filt:.2f}N\nlag_mm={lag_n*1000:+.1f}",
                        )
                    else:
                        write_status("FAIL_TOUCHOFF", f"No contact after {travel_m*100:.1f}cm")

                elif cmd.startswith("draw:"):
                    spec = cmd.split(":", 1)[1].strip()
                    custom_task = None
                    if spec.startswith("file:"):
                        fpath = Path(spec.split(":", 1)[1].strip())
                        if not fpath.exists():
                            write_status("ERR_DRAW", f"Stroke JSON not found: {fpath}")
                            continue
                        jdata = json.loads(fpath.read_text(encoding="utf-8"))
                        raw_strokes = [np.asarray(s, dtype=np.float64) for s in jdata.get("strokes", []) if len(s) >= 2]
                        task_name = str(jdata.get("name", fpath.stem))
                        custom_text = str(jdata.get("prompt", ""))[:40]
                        custom_task = DrawingTask(task_name, "llm_custom", raw_strokes)
                    elif spec.startswith("text:"):
                        task_name, custom_text = "text", spec.split(":", 1)[1]
                    else:
                        task_name, custom_text = spec, "HI G1!"

                    if not touchoff_done:
                        write_status("ERR_DRAW", "Run 'touchoff' first to lock exact marker tip height!")
                        continue

                    write_status("DRAWING", f"Stage 4 RL draw: {task_name} ({custom_text})")
                    task = custom_task if custom_task is not None else build_task(task_name, custom_text, args.board_w, args.board_h)
                    wps = plan_drawing_waypoints(
                        task.strokes_uv_m,
                        step_m=0.0018,
                        pen_up_z_m=0.026,
                        touch_down_steps=5,
                        lift_off_steps=5,
                        travel_step_m=0.011,
                    )
                    print(
                        f"[DRAW] '{task.name}' ({len(wps)} wps, {args.board_w*100:.0f}x{args.board_h*100:.0f}cm at c={np.round(c_board,3).tolist()})",
                        flush=True,
                    )
                    # Smooth approach to +3.2cm directly above first stroke start & re-tare air torque!
                    if wps:
                        p_draw_start = np.clip(
                            c_board + wps[0].u_m * u_ax + wps[0].v_m * v_ax + 0.032 * n_ax,
                            [safety.x_min, safety.y_min, safety.z_min + 0.01],
                            [safety.x_max, safety.y_max, safety.z_max],
                        )
                        _move_tip_smooth(p_draw_start, max_ticks=90, vel_lim=0.45, tol_m=0.012)
                        for _ in range(10):
                            _keep_arm_gravity()
                            if locked_grasp_q is not None:
                                dds.send_hand("right", locked_grasp_q, dq=0.50)
                            time.sleep(0.02)
                        qb_d0, dqb_d0, tb_d0, _, rt_air, _ = dds.snapshot()
                        kin.tare_air_torque(qb_d0, dqb_d0, tb_d0)
                    # Reset admittance fresh for this drawing
                    admittance = _ChatterFreeAdmittance(tool)
                    dds.set_arm_vel_limit(safety.vel_limit_rad_s)

                    bg = locked_grasp_q.copy() if locked_grasp_q is not None else np.array([0.92, 0.88, 0.94, 0.95, 0.95, 0.95])
                    wp_cursor = 0.0
                    prev_tip_uvz = np.zeros(3, dtype=np.float64)
                    prev_err_uv = np.zeros(2, dtype=np.float64)
                    err_uv_int = np.zeros(2, dtype=np.float64)
                    prev_act = np.zeros(7, dtype=np.float64)
                    prev_f = 0.0
                    prev_pd = False
                    contact_locked = False
                    gate_wait = 0
                    corner_wait = 0
                    unload_ticks = 0
                    recover_wait = 0
                    f_world_filt = np.zeros(3, dtype=np.float64)
                    errs_pd = []
                    fns_pd = []
                    aborted_draw = ""

                    for step_i in range(6000):
                        if stop_flag.is_set() or dds.safety_tripped.is_set() or wp_cursor >= len(wps) - 1:
                            break
                        # Allow emergency abort via cmd file during draw
                        if step_i % 25 == 0 and CMD_FILE.exists():
                            peek = CMD_FILE.read_text(encoding="utf-8").strip()
                            if peek.startswith(("stop", "retract", "abort")):
                                CMD_FILE.write_text("", encoding="utf-8")
                                aborted_draw = f"User cmd '{peek}'"
                                break
                        t0 = time.time()
                        qb, dqb, tb, gyro, rt, _ = dds.snapshot()
                        f_w_raw = kin.estimate_tip_wrench(qb, dqb, tb)
                        f_world_filt = 0.50 * f_w_raw + 0.50 * f_world_filt
                        f_n = float(max(0.0, np.dot(f_world_filt, n_ax)))
                        f_tang = np.array([float(np.dot(f_world_filt, u_ax)), float(np.dot(f_world_filt, v_ax))], dtype=np.float64)

                        if f_n > safety.max_force_estop_n:
                            aborted_draw = f"Force {f_n:.1f}N > {safety.max_force_estop_n:.1f}N"
                            print(f"[SAFETY] {aborted_draw} -> lifting immediately!", flush=True)
                            break

                        w_idx = int(np.clip(int(round(wp_cursor)), 0, len(wps) - 1))
                        wp = wps[w_idx]
                        wp_next = wps[min(w_idx + 1, len(wps) - 1)]

                        tip_pos, tip_rot = kin.get_right_tip_pose()
                        d_rel = tip_pos - c_board
                        tip_u = float(np.dot(d_rel, u_ax))
                        tip_v = float(np.dot(d_rel, v_ax))
                        tip_z = float(np.dot(d_rel, n_ax))
                        cur_uvz = np.array([tip_u, tip_v, tip_z], dtype=np.float64)
                        vel_uvz = (cur_uvz - prev_tip_uvz) / dt
                        err_u, err_v = wp.u_m - tip_u, wp.v_m - tip_v
                        err_uv = float(np.hypot(err_u, err_v))
                        tilt_fk = float(np.arccos(np.clip(np.dot(tip_rot[:, 0], -n_ax), -1.0, 1.0)))
                        f_tgt = max(tool.f_target, 0.5)
                        f_dot = (f_n - prev_f) / dt
                        t_del = float(np.linalg.norm(rt - rt_air))

                        if policy is not None and obs_rms is not None:
                            base_state = np.array(
                                [
                                    np.clip(err_u * 25.0, -3.0, 3.0),
                                    np.clip(err_v * 25.0, -3.0, 3.0),
                                    np.clip((wp.z_n - tip_z) * 25.0, -3.0, 3.0),
                                    np.clip(vel_uvz[0] * 3.0, -3.0, 3.0),
                                    np.clip(vel_uvz[1] * 3.0, -3.0, 3.0),
                                    np.clip(vel_uvz[2] * 3.0, -3.0, 3.0),
                                    1.0 if wp.pen_down else 0.0,
                                    np.clip(wp.curvature * 0.02, 0.0, 3.0),
                                    wp.tangent_u,
                                    wp.tangent_v,
                                ],
                                dtype=np.float32,
                            )
                            look = []
                            for k in range(1, 7):
                                wk = wps[min(w_idx + k, len(wps) - 1)]
                                look.extend(
                                    [
                                        np.clip((wk.u_m - wp.u_m) * 20.0, -3.0, 3.0),
                                        np.clip((wk.v_m - wp.v_m) * 20.0, -3.0, 3.0),
                                        np.clip((wk.z_n - wp.z_n) * 25.0, -3.0, 3.0),
                                        1.0 if wk.pen_down else 0.0,
                                    ]
                                )
                            tact = np.array(
                                [
                                    np.clip(f_n / f_tgt, 0.0, 4.0),
                                    np.clip((f_n - f_tgt) / f_tgt, -2.0, 3.0),
                                    np.clip(f_tang[0] / 3.0, -3.0, 3.0),
                                    np.clip(f_tang[1] / 3.0, -3.0, 3.0),
                                    np.clip(tilt_fk, 0.0, 1.5),
                                    np.clip(f_dot / 25.0, -3.0, 3.0),
                                    np.clip(prev_err_uv[0] * 25.0, -3.0, 3.0),
                                    np.clip(prev_err_uv[1] * 25.0, -3.0, 3.0),
                                    np.clip(t_del / 12.0, 0.0, 3.0),
                                ],
                                dtype=np.float32,
                            )
                            ctx = np.array(
                                [
                                    float(np.sin(tilt_from_vert)),
                                    float(np.cos(tilt_from_vert)),
                                    0.0,
                                    1.0 if tool.kind == "dry_erase" else 0.0,
                                    1.0 if tool.kind == "pen" else 0.0,
                                    1.0 if tool.kind == "pencil" else 0.0,
                                    args.board_w,
                                    args.board_h,
                                ],
                                dtype=np.float32,
                            )
                            q_up = np.concatenate([qb[list(WAIST_MOTOR_IDS)], qb[list(RIGHT_ARM_MOTOR_IDS)]]).astype(np.float32)
                            dq_a = np.clip(dqb[list(RIGHT_ARM_MOTOR_IDS)] * 0.35, -3.0, 3.0).astype(np.float32)
                            obs = np.concatenate(
                                [
                                    base_state,
                                    np.asarray(look, dtype=np.float32),
                                    tact,
                                    np.clip(rt / 15.0, 0.0, 3.0).astype(np.float32),
                                    ctx,
                                    prev_act.astype(np.float32),
                                    q_up,
                                    dq_a,
                                    np.clip(gyro, -3.0, 3.0).astype(np.float32),
                                ]
                            )
                            act = np.clip(
                                policy.act_deterministic(torch.as_tensor(obs_rms.normalize(obs)).unsqueeze(0)).squeeze(0).numpy(),
                                -1.0,
                                1.0,
                            )
                        else:
                            act = np.zeros(7, dtype=np.float64)

                        du, dv, dz_rl, dpitch = act[0] * 0.0040, act[1] * 0.0040, act[2] * 0.0040, act[3] * 0.08
                        advance = float(np.clip(1.0 + 0.35 * act[4], 0.50, 1.35))

                        # Hold exact conformed adaptive grasp (tiny RL micro-preload only, never loosens!)
                        gc = bg.copy()
                        gc[0] = float(np.clip(bg[0] + 0.02 * act[5], bg[0], min(1.0, bg[0] + 0.03)))
                        gc[2] = float(np.clip(bg[2] + 0.02 * act[6], bg[2], min(1.0, bg[2] + 0.03)))
                        gc[3] = float(np.clip(bg[3] + 0.02 * act[6], bg[3], min(1.0, bg[3] + 0.03)))
                        if step_i % 2 == 0:
                            dds.send_hand("right", gc, dq=0.50)

                        if wp.pen_down and not prev_pd:
                            contact_locked = False
                            gate_wait = 0
                            recover_wait = 0
                        elif not wp.pen_down and prev_pd:
                            gate_wait = 0
                            recover_wait = 0

                        z_adm = admittance.update(f_n, wp.pen_down, dt=dt)
                        if not wp.pen_down:
                            err_uv_int *= 0.55
                            corner_wait = 0
                            unload_ticks = 0
                            recover_wait = 0
                            if (tip_z < 0.012 or prev_pd) and (prev_pd or wp.z_n > 0.012) and gate_wait < 20:
                                u_cmd, v_cmd, z_cmd, advance = tip_u, tip_v, 0.036, 0.0
                                gate_wait += 1
                            elif wp.z_n < 0.022 and err_uv > 0.0045 and gate_wait < 24:
                                u_cmd, v_cmd, z_cmd, advance = wp.u_m + du, wp.v_m + dv, 0.024, 0.0
                                gate_wait += 1
                            else:
                                u_cmd, v_cmd, z_cmd = wp.u_m + du, wp.v_m + dv, wp.z_n + 0.25 * dz_rl
                                gate_wait = 0
                        else:
                            near_vertex = (wp.curvature >= 14.0) or (wp_next.curvature >= 14.0) or (not wp_next.pen_down)
                            vff_u = 0.85 * (wp_next.u_m - wp.u_m) if (wp_next.pen_down and contact_locked and not near_vertex) else 0.0
                            vff_v = 0.85 * (wp_next.v_m - wp.v_m) if (wp_next.pen_down and contact_locked and not near_vertex) else 0.0
                            err_uv_int = np.clip(err_uv_int * 0.86 + np.array([err_u, err_v]) * 0.10, -0.0040, 0.0040)
                            u_cmd = wp.u_m + vff_u + float(np.clip(0.62 * err_u + err_uv_int[0], -0.009, 0.009)) + du
                            v_cmd = wp.v_m + vff_v + float(np.clip(0.62 * err_v + err_uv_int[1], -0.009, 0.009)) + dv
                            # Real-G1 compliant plane-bounded z_cmd: yields smoothly up to +6mm on slightly high/tilted board edges!
                            z_hi_yield = 0.0065 if f_n > 3.2 else 0.0015
                            z_cmd = float(np.clip(z_adm + dz_rl, -0.0075, z_hi_yield))
                            if wp.curvature > 10.0:
                                advance *= float(np.clip(1.0 - 0.015 * (wp.curvature - 10.0), 0.45, 1.0))
                            if not contact_locked:
                                z_surf_est = -0.0025
                                if tip_z <= 0.003 and (f_n >= 1.2 or tip_z <= 0.0005):
                                    contact_locked = True
                                    admittance.anchor_at_contact(-0.0030)
                                    z_cmd = -0.0035 + 0.5 * dz_rl
                                    gate_wait = 0
                                elif gate_wait >= 32:
                                    contact_locked = True
                                    z_cmd = -0.0035
                                    gate_wait = 0
                                else:
                                    step_dn = 0.0035 if tip_z > 0.008 else 0.0015
                                    z_cmd = max(-0.0050, tip_z - step_dn)
                                    advance = 0.0
                                    gate_wait += 1
                            elif (not wp_next.pen_down) and unload_ticks < 3:
                                if err_uv > 0.0020 and corner_wait < 4 and unload_ticks == 0:
                                    advance = 0.0
                                    corner_wait += 1
                                else:
                                    u_cmd, v_cmd, z_cmd = wp.u_m, wp.v_m, 0.024 + 0.009 * unload_ticks
                                    unload_ticks += 1
                                    if tip_z < 0.012 and unload_ticks < 3:
                                        advance = 0.0
                            elif wp.curvature >= 18.0 and err_uv > 0.0020 and corner_wait < 3:
                                advance = 0.0
                                corner_wait += 1
                            else:
                                corner_wait = 0
                                recover_wait = 0
                            if contact_locked:
                                errs_pd.append(err_uv * 1000.0)
                                fns_pd.append(f_n)

                        p_tgt = c_board + u_cmd * u_ax + v_cmd * v_ax + z_cmd * n_ax
                        p_tgt = np.clip(p_tgt, [safety.x_min, safety.y_min, safety.z_min], [safety.x_max, safety.y_max, safety.z_max])
                        d_ax = kin.desired_tool_axis(
                            n_ax, v_ax, tool.preferred_tilt_rad, u_axis=u_ax, pitch_trim_rad=dpitch, surf_tilt_from_vert_rad=tilt_from_vert
                        )
                        q_r_cmd, _ = kin.solve_right_arm_ik(
                            p_tgt, d_ax, q_r_cmd, dt=dt, ori_weight=0.08, vel_limit=safety.vel_limit_rad_s, u_ax=u_ax, v_ax=v_ax, n_ax=n_ax
                        )
                        dds.set_right_arm(q_r_cmd, kin.compute_arm_gravity_tau(safety.max_tau_ff_nm))

                        prev_tip_uvz = cur_uvz
                        prev_err_uv = np.array([err_u, err_v], dtype=np.float64)
                        prev_act = act.copy()
                        prev_f = f_n
                        prev_pd = wp.pen_down
                        wp_cursor += advance

                        if step_i % 50 == 0:
                            print(
                                f"  [DRAW {wp_cursor/max(len(wps)-1,1)*100:4.0f}%] tip={np.round(tip_pos,3).tolist()} "
                                f"Fn={f_n:4.2f}N err={err_uv*1000:4.1f}mm z_adm={z_adm*1000:+.1f}mm",
                                flush=True,
                            )
                        time.sleep(max(0.0, dt - (time.time() - t0)))

                    # Lift cleanly back up to hover pose above whiteboard!
                    p_hover_done = np.clip(
                        c_board + 0.095 * n_ax,
                        [safety.x_min, safety.y_min, safety.z_min + 0.02],
                        [safety.x_max, safety.y_max, safety.z_max],
                    )
                    _move_tip_smooth(p_hover_done, max_ticks=90, vel_lim=0.55, tol_m=0.015)
                    capture_d435_ir(args.d435_ir_idx, PHOTO_FILE)
                    pct = wp_cursor / max(len(wps) - 1, 1) * 100.0
                    mean_err = float(np.mean(errs_pd)) if errs_pd else 0.0
                    mean_fn = float(np.mean(fns_pd)) if fns_pd else 0.0
                    write_status(
                        "DONE_DRAW",
                        f"task={task.name}\npct={pct:.0f}%\nmean_err_mm={mean_err:.2f}\n"
                        f"mean_Fn={mean_fn:.2f}N\nabort={aborted_draw or 'none'}",
                    )

                else:
                    write_status("UNKNOWN_CMD", f"cmd={cmd}")

            time.sleep(max(0.0, dt - (time.time() - t_loop)))

        # Normal exit or idle timeout -> safe reverse behind-torso retract before releasing kp!
        _safe_retract_now()
        write_status("DONE_RETRACT", "Retracted behind torso and releasing gantry-lowcmd cleanly")

    except Exception as exc:
        write_status("ERROR", str(exc))
        raise
    finally:
        print(f"[GANTRY-LOWCMD] Ramping kp 1 -> 0 over {safety.ramp_s:.1f}s (legs remain kp=0)...", flush=True)
        dds.release()
        print("[GANTRY-LOWCMD] Released cleanly.", flush=True)


if __name__ == "__main__":
    main()
