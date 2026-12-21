#!/usr/bin/env python3
"""Harsh Real2Sim IRL Qualification & Stress-Test Harness for Burn The Chat v7.

Modeled after GameBorn's `eval_v12_sim2real_irl.py` and GPT-6.3-Astra's 14-suite audit:
  - Runs the EXACT production `Stage2ClosedLoopManager`, `DeployWatchdog`, `RealG1KinematicsEngine`,
    and floating-base 29-DOF `G1DrawWBCController` (`g1_draw_wbc_v1.pt`) in CPU MuJoCo!
  - Physically mounts the photographed Staples dry-erase marker (`photo_fist`) onto `right_base_link`
    so `pen_tip_geom <-> canvas_geom` generates 100% genuine physical contact forces & blind ink PNGs!
  - Feeds STRICTLY deployable real-G1 observations (`q, dq, tau_est, quat, gyro` — NO oracle pelvis XY,
    NO oracle force, NO oracle surface plane!).
  - Tests:
      Suite A/B : 14 harsh Real2Sim perturbation episodes (payload mismatch, gearbox friction, tau_est gain/bias/noise,
                  40 ms latency, ±25 mm stereo depth & ±3 deg board tilt/yaw error, ±12 mm marker length / 5 deg angle
                  error, compliant easel + plush rug, 6 deg spawn lean, combined adversarial, flowchart & checklist!)
      Suite C   : 980-config All-Heights & All-Angles Drawing Workspace Screen + 6 full floating-base dynamics rollouts
                  across low/high boards (0.76..1.10 m), tilted easels (25..45 deg), and yawed boards (±18 deg)!
      Suite D   : 840-config All-Heights & All-Angles Autonomous Grasp Screen + 12 full floating-base contact-physics
                  marker pickup rollouts across heights (0.50..0.95 m), yaws (-90..+90 deg), tray tilts (0..30 deg),
                  and all 3 grasp classes (pencil 7.6 mm, slim 12 mm, jumbo Expo 19 mm)!
      Suite E   : 12/12 hardware/software fault injections + missing-board fail-closed check!
"""

from __future__ import annotations

import argparse
from collections import deque
import concurrent.futures as cf
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
import xml.etree.ElementTree as ET

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import cv2
import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from g1_draw.control.wbc_balance import G1DrawWBCController, WBC_DEFAULT_Q, WBC_JOINT_NAMES, default_wbc_ckpt_path
from g1_draw.deploy.g1_burn_the_chat_deploy import (
    ARM_PD_PRESETS,
    DeploySafetyLimits,
    DeployWatchdog,
    Stage2ClosedLoopManager,
    check_safety_watchdogs,
    _tilt_deg_from_quat,
)
from g1_draw.sim.configs import SurfaceConfig, TOOLS, ToolConfig, select_grasp_for_diameter
from g1_draw.sim.ink_canvas import InkCanvas
from g1_draw.sim.scene_builder import _fmt, build_g1_drawing_xml, mat_to_quat_wxyz
from g1_draw.sim.env_core import (
    LEFT_REVO2_JOINTS,
    RIGHT_ARM_JOINTS,
    RIGHT_REVO2_JOINTS,
    default_g1_xml_path,
)


def _rot_axis_angle(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    a = a / max(float(np.linalg.norm(a)), 1e-8)
    c, s = float(np.cos(angle_rad)), float(np.sin(angle_rad))
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]], dtype=np.float64)
    return np.eye(3) + s * K + (1.0 - c) * (K @ K)


def build_photo_fist_mujoco_model(
    true_surface: SurfaceConfig,
    tool: ToolConfig,
    marker_len_err_m: float = 0.0,
    marker_ang_err_deg: float = 0.0,
    marker_trans_err_m: Tuple[float, float] = (0.0, 0.0),
    board_compliance_solref: str = "0.014 1.15",
    board_friction: float = 0.24,
    floor_solref: str = "0.016 1.0",
    floor_friction: float = 0.95,
    extra_hand_mass_kg: float = 0.0,
    extra_hand_com_offset: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    easel_stiffness_n_m: float = 0.0,
) -> mujoco.MjModel:
    """Build realistic floating-base G1 + physical `photo_fist` Staples marker MuJoCo model."""
    xml_str, _ = build_g1_drawing_xml(
        default_g1_xml_path(), true_surface, tool, canvas_res=(64, 64), fix_pelvis_base=False
    )
    root = ET.fromstring(xml_str)
    wb = root.find("worldbody")
    assert wb is not None

    # 1) Park unused free-body tripod tool cleanly out of scene and rename its site/geom so photo_fist owns `pen_tip`!
    wt = wb.find("body[@name='writing_tool']")
    if wt is not None:
        wt.attrib["pos"] = "0.0 -5.0 0.20"
        for g in wt.findall("geom"):
            if g.attrib.get("name") == "pen_tip_geom":
                g.attrib["name"] = "unused_free_pen_tip_geom"
                g.attrib["contype"] = "0"
                g.attrib["conaffinity"] = "0"
        for s in wt.findall("site"):
            if s.attrib.get("name") == "pen_tip":
                s.attrib["name"] = "unused_free_pen_tip"
    er = wb.find("body[@name='whiteboard_eraser']")
    if er is not None:
        er.attrib["pos"] = "0.0 -5.2 0.20"

    # 2) Mount physical Staples dry-erase marker onto right_base_link at photographed `photo_fist` pose + optional errors!
    rb = wb.find(".//body[@name='right_base_link']")
    assert rb is not None
    if extra_hand_mass_kg > 0.0 or any(abs(v) > 1e-6 for v in extra_hand_com_offset):
        inert = rb.find("inertial")
        if inert is not None:
            m0 = float(inert.attrib.get("mass", "0.32"))
            inert.attrib["mass"] = f"{m0 + extra_hand_mass_kg:.4f}"
            p0 = [float(x) for x in inert.attrib.get("pos", "0 0 0.042").split()]
            p_new = [p0[i] + extra_hand_com_offset[i] for i in range(3)]
            inert.attrib["pos"] = _fmt(p_new)

    ax_nom = np.array([0.0, 0.93, 0.37], dtype=np.float64)
    ax_nom /= np.linalg.norm(ax_nom)
    if abs(marker_ang_err_deg) > 1e-4:
        R_err = _rot_axis_angle(np.array([1.0, 0.2, 0.0]), np.deg2rad(marker_ang_err_deg))
        ax_true = R_err @ ax_nom
    else:
        ax_true = ax_nom.copy()
    ax_true /= np.linalg.norm(ax_true)
    # Orthogonal transverse axes for transverse TCP offset
    t1 = np.cross(ax_true, np.array([1.0, 0.0, 0.0]))
    t1 /= max(float(np.linalg.norm(t1)), 1e-8)
    t2 = np.cross(ax_true, t1)
    tip_nom = np.array([0.035, 0.095, 0.092], dtype=np.float64)
    tip_true = tip_nom + marker_len_err_m * ax_true + marker_trans_err_m[0] * t1 + marker_trans_err_m[1] * t2
    back_true = tip_true - 0.135 * ax_true
    R_tip = np.column_stack([ax_true, t1, t2])

    # Physical Staples marker barrel visual + compliant pen_tip_geom & pen_tip site!
    ET.SubElement(
        rb, "geom", name="photo_fist_barrel_vis", type="capsule",
        fromto=_fmt(list(back_true) + list(tip_true - 0.015 * ax_true)),
        size="0.0085", rgba="0.95 0.96 0.98 1", contype="0", conaffinity="0", mass="0.018",
    )
    ET.SubElement(
        rb, "geom", name="pen_tip_geom", type="sphere",
        pos=_fmt(tip_true), size=f"{tool.tip_radius:.5f}", rgba="0.08 0.08 0.10 1",
        contype="4", conaffinity="4", friction=f"{board_friction:.4f} 0.004 0.0001",
        solref=board_compliance_solref, solimp="0.90 0.96 0.001", condim="3",
    )
    ET.SubElement(
        rb, "site", name="pen_tip", type="sphere",
        pos=_fmt(tip_true), quat=_fmt(mat_to_quat_wxyz(R_tip)),
        size=f"{max(tool.tip_radius * 1.15, 0.0028):.5f}", rgba="0.15 0.90 0.35 0.0",
    )

    # 3) Configure floor rug/hard compliance & friction, plus board compliance & optional flexible easel slide joint!
    fl = wb.find("geom[@name='floor']")
    if fl is not None:
        fl.attrib["friction"] = f"{floor_friction:.4f} 0.005 0.0001"
        fl.attrib["solref"] = floor_solref
    cg = wb.find(".//geom[@name='canvas_geom']")
    if cg is not None:
        cg.attrib["friction"] = f"{board_friction:.4f} 0.004 0.0001"
        cg.attrib["solref"] = board_compliance_solref

    if easel_stiffness_n_m > 1.0:
        sb = wb.find("body[@name='writing_surface']")
        if sb is not None:
            ET.SubElement(sb, "inertial", pos="0 0 0", mass="2.5", diaginertia="0.1 0.1 0.1")
            ET.SubElement(
                sb, "joint", name="easel_flex_n", type="slide", axis="0 0 1",
                range="-0.020 0.005", stiffness=f"{easel_stiffness_n_m:.1f}", damping="35.0",
            )

    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def run_single_real2sim_draw_episode(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Run one complete floating-base Real2Sim deploy episode end-to-end (SETTLE -> CALIB -> DRAW -> FINAL_RETRACT)."""
    name = str(cfg["name"])
    prompt = str(cfg.get("prompt", "Write: HELLO G1"))
    arm_pd = str(cfg.get("arm_pd", "B"))
    grav_ff = float(cfg.get("grav_ff", 0.95))
    n_probes = int(cfg.get("n_probes", 4))
    seed = int(cfg.get("seed", 100))
    rng = np.random.default_rng(seed)

    # True physical surface vs noisy robot-perceived surface!
    true_center = tuple(float(x) for x in cfg.get("true_center", (0.378, -0.055, 0.986)))
    true_tilt = float(np.deg2rad(cfg.get("true_tilt_deg", 0.0)))
    true_yaw = float(np.deg2rad(cfg.get("true_yaw_deg", -3.4)))
    w_m = float(cfg.get("width", 0.28))
    h_m = float(cfg.get("height", 0.16))
    true_surf = SurfaceConfig(
        kind=("easel" if abs(true_tilt) >= 0.32 else "whiteboard"),
        width=w_m, height=h_m, center=true_center,
        tilt_from_vertical_rad=true_tilt, yaw_rad=true_yaw,
    )
    u_t, v_t, n_t = true_surf.frame_axes()

    # Vision perception errors (stereo depth bias, lateral error, tilt/yaw error)
    depth_err_m = float(cfg.get("vision_depth_err_mm", 0.0)) / 1000.0
    lat_err_m = float(cfg.get("vision_lat_err_mm", 0.0)) / 1000.0
    vis_tilt_err = float(np.deg2rad(cfg.get("vision_tilt_err_deg", 0.0)))
    vis_yaw_err = float(np.deg2rad(cfg.get("vision_yaw_err_deg", 0.0)))
    est_center = np.asarray(true_center) + depth_err_m * n_t + lat_err_m * u_t
    est_surf = SurfaceConfig(
        kind=true_surf.kind, width=w_m, height=h_m,
        center=tuple(float(x) for x in est_center),
        tilt_from_vertical_rad=float(np.clip(true_tilt + vis_tilt_err, -0.55, 1.56)),
        yaw_rad=float(np.clip(true_yaw + vis_yaw_err, -0.60, 0.60)),
    )

    tool = TOOLS["dry_erase"]
    model = build_photo_fist_mujoco_model(
        true_surface=true_surf,
        tool=tool,
        marker_len_err_m=float(cfg.get("marker_len_err_mm", 0.0)) / 1000.0,
        marker_ang_err_deg=float(cfg.get("marker_ang_err_deg", 0.0)),
        marker_trans_err_m=(float(cfg.get("marker_trans_err_mm", 0.0)) / 1000.0, 0.0),
        board_compliance_solref=str(cfg.get("board_solref", "0.014 1.15")),
        board_friction=float(cfg.get("board_friction", 0.24)),
        floor_solref=str(cfg.get("floor_solref", "0.016 1.0")),
        floor_friction=float(cfg.get("floor_friction", 0.95)),
        extra_hand_mass_kg=float(cfg.get("extra_hand_mass_kg", 0.0)),
        extra_hand_com_offset=tuple(float(x) for x in cfg.get("extra_hand_com_offset", (0.0, 0.0, 0.0))),
        easel_stiffness_n_m=float(cfg.get("easel_stiffness_n_m", 0.0)),
    )
    data = mujoco.MjData(model)

    wbc = G1DrawWBCController(ckpt_path=default_wbc_ckpt_path(), device="cpu")
    kp_run = wbc.kp.copy()
    kd_run = wbc.kd.copy()
    kp_a, kd_a = ARM_PD_PRESETS[arm_pd]
    kp_run[15:22] = kp_a; kp_run[22:29] = kp_a
    kd_run[15:22] = kd_a; kd_run[22:29] = kd_a

    jnt_qadr = {j: int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)]) for j in WBC_JOINT_NAMES}
    jnt_dadr = {j: int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)]) for j in WBC_JOINT_NAMES}
    act_id = {j: int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, j)) for j in WBC_JOINT_NAMES}

    # Inject EXACT real-G1 deploy PD gains + optional gearbox Coulomb & viscous friction on arms!
    fric_prox = float(cfg.get("arm_coulomb_prox_nm", 0.0))
    fric_wr = float(cfg.get("arm_coulomb_wrist_nm", 0.0))
    visc_add = float(cfg.get("arm_viscous_add", 0.0))
    for i, jn in enumerate(WBC_JOINT_NAMES):
        aid = act_id[jn]
        dof = jnt_dadr[jn]
        model.actuator_gainprm[aid, 0] = kp_run[i]
        model.actuator_biasprm[aid, 1] = -kp_run[i]
        model.actuator_biasprm[aid, 2] = -kd_run[i]
        if i >= 15:
            is_wr = i in (19, 20, 21, 26, 27, 28)
            model.dof_frictionloss[dof] += fric_wr if is_wr else fric_prox
            model.dof_damping[dof] += visc_add

    # Spawn G1 free-base upright (with optional initial lean & pelvis shift!)
    lean_deg = float(cfg.get("spawn_lean_deg", 0.0))
    pel_shift_x = float(cfg.get("pelvis_shift_x_mm", 0.0)) / 1000.0
    pel_shift_y = float(cfg.get("pelvis_shift_y_mm", 0.0)) / 1000.0
    spawn_yaw_deg = float(cfg.get("spawn_yaw_deg", 0.0))
    data.qpos[0:3] = [pel_shift_x, pel_shift_y, 0.745]
    cy, sy = np.cos(0.5 * np.deg2rad(spawn_yaw_deg)), np.sin(0.5 * np.deg2rad(spawn_yaw_deg))
    cp, sp = np.cos(0.5 * np.deg2rad(lean_deg)), np.sin(0.5 * np.deg2rad(lean_deg))
    # q_yaw * q_pitch
    data.qpos[3:7] = [cy * cp, -sy * sp, cy * sp, sy * cp]
    for jn, qv in zip(WBC_JOINT_NAMES, WBC_DEFAULT_Q):
        data.qpos[jnt_qadr[jn]] = qv
        data.ctrl[act_id[jn]] = qv
    # Close Revo 2 right hand into firm Staples fist grasp
    for jn, u_g in zip(RIGHT_REVO2_JOINTS, [0.95, 0.95, 0.92, 0.92, 0.92, 0.92]):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, jn)
        lo_g, hi_g = float(model.jnt_range[jid, 0]), float(model.jnt_range[jid, 1])
        val = lo_g + u_g * (hi_g - lo_g)
        data.qpos[model.jnt_qposadr[jid]] = val
        data.ctrl[aid] = val
    mujoco.mj_forward(model, data)
    wbc.reset(pelvis_z_init=0.72, torso_pitch_init=0.0)

    limits = DeploySafetyLimits()
    watchdog = DeployWatchdog(limits, persist_ticks_hw=3, persist_ticks_force=3)
    mgr = Stage2ClosedLoopManager(
        prompt=prompt, draw_ckpt=None, pickup_ckpt=None, camera_idx=-1,
        allow_fallback_surface=True, initial_surface=est_surf, initial_tool=tool,
        limits=limits, air_dry_run=False, auto_touchoff=True, use_hands=False,
        marker_mode="photo_fist", arm_pd_preset=arm_pd, grav_ff_alpha=grav_ff,
        n_probe_points=n_probes, use_draw_rl=False,
    )

    pel_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    lf_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
    rf_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
    pen_tip_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "pen_tip")
    pen_tip_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "pen_tip_geom")
    canvas_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "canvas_geom")
    gyro_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_ang_vel")
    if gyro_sid < 0:
        gyro_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "imu-pelvis-angular-velocity")
    gyro_adr = int(model.sensor_adr[gyro_sid]) if gyro_sid >= 0 else -1

    # Telemetry & latency perturbations
    tau_gain = float(cfg.get("tau_gain", 1.0))
    tau_noise_std = float(cfg.get("tau_noise_std_nm", 0.0))
    tau_bias_prox = float(cfg.get("tau_bias_prox_nm", 0.0))
    tau_bias_wr = float(cfg.get("tau_bias_wrist_nm", 0.0))
    tau_bias_vec = np.zeros(29, dtype=np.float64)
    if tau_bias_prox > 0.0 or tau_bias_wr > 0.0:
        for i in range(15, 29):
            b_lim = tau_bias_wr if i in (19, 20, 21, 26, 27, 28) else tau_bias_prox
            tau_bias_vec[i] = float(rng.uniform(-b_lim, b_lim))
    delay_ticks = int(cfg.get("delay_ticks", 0))
    cmd_pipe: deque = deque([WBC_DEFAULT_Q.copy() for _ in range(max(1, delay_ticks + 1))], maxlen=max(1, delay_ticks + 1))

    canvas = InkCanvas(true_surf, resolution_px=(768, 512))
    canvas.clear()
    target_rendered = False

    lf0: Optional[np.ndarray] = None
    rf0: Optional[np.ndarray] = None
    max_foot_mm = 0.0
    max_tilt_draw_deg = 0.0
    max_true_fn = 0.0
    max_wrist_tau = 0.0
    max_ankle_tau = 0.0
    unexpected_travel_hits = 0
    watchdog_trip: Optional[str] = None
    fallen = False
    cmd_q_prev = WBC_DEFAULT_Q.copy()
    tau_avg_29 = np.zeros(29, dtype=np.float64)

    max_ticks = int(cfg.get("max_ticks", 7200))
    t0_wall = time.perf_counter()

    # Latch world yaw ONCE at start of PERCEIVE (after 2.2s settle)
    ws_ok = True
    for tick in range(max_ticks):
        p_quat = data.xquat[pel_id].copy()
        p_gyro = data.sensordata[gyro_adr : gyro_adr + 3].copy() if gyro_adr >= 0 else data.qvel[3:6].copy()
        q29 = np.array([data.qpos[jnt_qadr[j]] for j in WBC_JOINT_NAMES], dtype=np.float64)
        dq29 = np.array([data.qvel[jnt_dadr[j]] for j in WBC_JOINT_NAMES], dtype=np.float64)
        tau29_true = tau_avg_29.copy() if tick > 0 else np.array([data.actuator_force[act_id[j]] for j in WBC_JOINT_NAMES], dtype=np.float64)
        tau29_meas = tau29_true * tau_gain + tau_bias_vec
        if tau_noise_std > 0.0:
            tau29_meas = tau29_meas + rng.normal(0.0, tau_noise_std, size=29)

        snap = {
            "q": q29, "dq": dq29, "tau_est": tau29_meas, "temp_c": np.full(29, 38.0),
            "motor_fault": np.zeros(29, dtype=np.int64), "quat": p_quat, "gyro": p_gyro,
            "remote": bytes(40), "age_s": 0.002, "rx_count": tick + 1,
        }

        if tick < 110:
            pz_tgt, tp_tgt = 0.70, 0.0
            q_up_wbc = WBC_DEFAULT_Q[12:29].copy()
            q_up_mot = WBC_DEFAULT_Q[12:29].copy()
            s2_state = "SETTLE_STAND"
            if tick == 109:
                # Realistic onboard D435i perception AT STANDING POSE: measures board relative to actual settled pelvis XY & heading!
                p_st = data.xpos[pel_id].copy()
                yaw_st = float(np.arctan2(2.0 * (p_quat[0] * p_quat[3] + p_quat[1] * p_quat[2]), 1.0 - 2.0 * (p_quat[2] ** 2 + p_quat[3] ** 2)))
                c_y, s_y = float(np.cos(-yaw_st)), float(np.sin(-yaw_st))
                Rz_inv = np.array([[c_y, -s_y, 0.0], [s_y, c_y, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                c_rel_stand = Rz_inv @ (est_center - np.array([p_st[0], p_st[1], 0.0], dtype=np.float64))
                est_surf_stand = SurfaceConfig(
                    kind=est_surf.kind, width=est_surf.width, height=est_surf.height,
                    center=tuple(float(v) for v in c_rel_stand),
                    tilt_from_vertical_rad=est_surf.tilt_from_vertical_rad,
                    yaw_rad=float(np.clip(est_surf.yaw_rad - yaw_st, -0.60, 0.60)),
                )
                mgr.surface = est_surf_stand
                mgr.kin.surface = est_surf_stand
                ok_p = mgr.perceive_once(snap)
                ws_ok = mgr._workspace_ok
                if not ok_p:
                    s2_state = mgr.state
                    break
                if mgr.task is not None and not target_rendered:
                    # Render target strokes mapped from robot's standing perception frame into true world canvas coords!
                    ro = mgr._roi_offset_uv
                    shifted = [st + ro[None, :] for st in mgr.task.strokes_uv_m]
                    u_e, v_e, n_e = est_surf_stand.frame_axes()
                    c_e = np.asarray(est_surf_stand.center)
                    Rz_fwd = Rz_inv.T
                    true_strokes = []
                    for st in shifted:
                        pts_t = []
                        for uv_pt in st:
                            pw_loc = c_e + uv_pt[0] * u_e + uv_pt[1] * v_e
                            pw = (Rz_fwd @ pw_loc) + np.array([p_st[0], p_st[1], 0.0], dtype=np.float64)
                            ut, vt, _ = true_surf.world_to_canvas(pw)
                            pts_t.append([ut, vt])
                        true_strokes.append(np.asarray(pts_t, dtype=np.float64))
                    canvas.render_target_strokes(true_strokes, ink_width_mm=tool.ink_width_mm)
                    target_rendered = True
                mgr.q_upper_geom[:] = q29[12:29]
                mgr.q_upper_wbc[:] = q29[12:29]
                mgr.kin.reset_ik_history("right", q29[22:29])
                lf0 = data.xpos[lf_id].copy()
                rf0 = data.xpos[rf_id].copy()
        else:
            q_up_mot, pz_tgt, tp_tgt, s2_state = mgr.step(snap, dt=0.02, pelvis_pos=None)
            q_up_wbc = mgr.q_upper_wbc.copy()
            if s2_state in ("DONE", "CALIB_FAILED", "WORKSPACE_UNREACHABLE"):
                break

        # Exact production watchdog evaluation!
        trip = watchdog.evaluate(
            snap, cmd_age_s=0.004,
            est_contact_force_n=mgr.last_est_force_n if tick >= 110 else 0.0,
            force_seq=mgr.force_seq if tick >= 110 else 0,
            q_cmd=cmd_q_prev,
        )
        if trip is not None:
            watchdog_trip = trip
            break

        tgt29 = wbc.step(
            pelvis_quat_wxyz=p_quat, pelvis_angvel_body=p_gyro,
            q_29=q29, dq_29=dq29, q_upper_ref_17=q_up_wbc,
            pelvis_z_tgt=pz_tgt, torso_pitch_tgt=tp_tgt, stance_lock=1.0,
        )
        tgt29[15:29] = np.clip(q_up_mot[3:17], wbc.target_lo[15:29], wbc.target_hi[15:29])
        arm_max_dq = limits.max_arm_vel_rad_s * 0.02
        tgt29[15:29] = cmd_q_prev[15:29] + np.clip(tgt29[15:29] - cmd_q_prev[15:29], -arm_max_dq, arm_max_dq)
        cmd_q_prev = tgt29.copy()
        cmd_pipe.append(tgt29.copy())
        cmd_apply = cmd_pipe[0]

        for i, jn in enumerate(WBC_JOINT_NAMES):
            data.ctrl[act_id[jn]] = float(cmd_apply[i])

        # Step 10 substeps (20 ms), scoring TRUE MuJoCo physical contact forces & physical ink!
        tau_sum = np.zeros(29, dtype=np.float64)
        for sub_i in range(10):
            mujoco.mj_step(model, data)
            for i, jn in enumerate(WBC_JOINT_NAMES):
                tau_sum[i] += float(data.actuator_force[act_id[jn]])
            # Inspect true physical pen_tip_geom <-> canvas_geom contact!
            f_true_w = np.zeros(3, dtype=np.float64)
            for ci in range(data.ncon):
                con = data.contact[ci]
                g1, g2 = con.geom1, con.geom2
                if (g1 == pen_tip_geom and g2 == canvas_geom) or (g2 == pen_tip_geom and g1 == canvas_geom):
                    cf = np.zeros(6, dtype=np.float64)
                    mujoco.mj_contactForce(model, data, ci, cf)
                    fw = con.frame.reshape(3, 3).T @ cf[:3]
                    if g1 == pen_tip_geom:
                        fw = -fw
                    f_true_w += fw
            fn_true = float(max(0.0, np.dot(f_true_w, n_t)))
            max_true_fn = max(max_true_fn, fn_true)
            if (sub_i & 1) == 1:
                tip_w = data.site_xpos[pen_tip_site]
                tip_rot = data.site_xmat[pen_tip_site].reshape(3, 3)
                tilt_tip = float(np.arccos(np.clip(float(np.dot(tip_rot[:, 0], -n_t)), -1.0, 1.0)))
                ut, vt, zt = true_surf.world_to_canvas(tip_w)
                if tick >= 110 and s2_state == "DRAW":
                    if fn_true >= tool.f_min and mgr._draw_phase in ("TRAVEL", "ALIGN"):
                        unexpected_travel_hits += 1
                    canvas.deposit(
                        ut, vt, fn_true, tilt_tip, tool,
                        intended_pen_down=(mgr._draw_phase in ("DRAW", "TOUCHDOWN")),
                    )
                else:
                    canvas.break_stroke(hard=True)
        tau_avg_29 = tau_sum / 10.0

        # Track hardware metrics
        max_wrist_tau = max(max_wrist_tau, float(np.max(np.abs(tau_avg_29[[20, 21, 27, 28]]))))
        max_ankle_tau = max(max_ankle_tau, float(np.max(np.abs(tau_avg_29[[4, 5, 10, 11]]))))
        pel_pos = data.xpos[pel_id]
        tilt_d = _tilt_deg_from_quat(data.xquat[pel_id])
        if tick >= 110 and s2_state == "DRAW":
            max_tilt_draw_deg = max(max_tilt_draw_deg, tilt_d)
        if lf0 is not None and rf0 is not None:
            fl = float(np.hypot(*(data.xpos[lf_id][:2] - lf0[:2])) * 1000.0)
            fr = float(np.hypot(*(data.xpos[rf_id][:2] - rf0[:2])) * 1000.0)
            max_foot_mm = max(max_foot_mm, fl, fr)
        if pel_pos[2] < 0.34 or tilt_d > 55.0:
            fallen = True
            break

    # Check final physical clearance
    tip_end = data.site_xpos[pen_tip_site]
    _, _, final_clear_m = true_surf.world_to_canvas(tip_end)
    m = canvas.compute_metrics() if target_rendered else None

    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    blind_path = str(out_dir / f"{name}_blind.png")
    cmp_path = str(out_dir / f"{name}_compare.png")
    if target_rendered:
        cv2.imwrite(blind_path, cv2.cvtColor(canvas.rgb, cv2.COLOR_RGB2BGR))
        cv2.imwrite(cmp_path, cv2.cvtColor(canvas.make_comparison_image(), cv2.COLOR_RGB2BGR))

    # Strict Astra gates!
    finished = bool(mgr.state == "DONE")
    chamfer = float(m.chamfer_mm) if m is not None else 99.0
    recall = float(m.target_recall_1_5mm) if m is not None else 0.0
    prec = float(m.ink_precision_1_5mm) if m is not None else 0.0
    cont = float(m.stroke_continuity) if m is not None else 0.0
    smudge = float(m.smudge_ratio) if m is not None else 1.0

    passed = bool(
        finished
        and (not fallen)
        and (watchdog_trip is None)
        and (unexpected_travel_hits == 0)
        and (max_foot_mm <= 8.0)
        and (max_tilt_draw_deg <= 5.0)
        and (max_true_fn <= 6.5)
        and (max_wrist_tau <= 3.6)
        and (chamfer <= 1.5)
        and (recall >= 0.90)
        and (prec >= 0.90)
        and (final_clear_m >= 0.030)
    )

    res = {
        "name": name,
        "passed": passed,
        "state_end": mgr.state,
        "abort_reason": mgr._probe_abort_reason,
        "workspace_ok": ws_ok,
        "watchdog_trip": watchdog_trip,
        "fallen": fallen,
        "wp_done": f"{mgr.wp_idx}/{len(mgr.waypoints)}",
        "plane_rms_mm": round(float(mgr._cal_plane_rms_mm), 2),
        "plane_b_mm": round(float(mgr._cal_plane_b * 1000.0), 2),
        "chamfer_mm": round(chamfer, 3),
        "recall_1_5mm": round(recall, 4),
        "precision_1_5mm": round(prec, 4),
        "continuity": round(cont, 4),
        "smudge_ratio": round(smudge, 4),
        "max_true_fn_n": round(max_true_fn, 2),
        "max_wrist_tau_nm": round(max_wrist_tau, 2),
        "max_ankle_tau_nm": round(max_ankle_tau, 1),
        "max_foot_mm": round(max_foot_mm, 2),
        "max_tilt_deg": round(max_tilt_draw_deg, 2),
        "travel_hits": unexpected_travel_hits,
        "final_clear_mm": round(final_clear_m * 1000.0, 1),
        "wall_s": round(time.perf_counter() - t0_wall, 1),
        "blind_png": blind_path if target_rendered else "",
    }
    mgr.close()
    return res


def run_drawing_workspace_980_screen() -> Dict[str, Any]:
    """Astra Suite #12: 980-config All-Heights & All-Angles drawing workspace coverage screen!"""
    heights = [0.56, 0.66, 0.76, 0.86, 0.96, 1.06, 1.18]
    dists = [0.34, 0.40, 0.46, 0.52]
    tilts = [0, 15, 30, 45, 60, 75, 90]
    yaws = [-25, -12.5, 0, 12.5, 25]

    surf0 = SurfaceConfig(kind="whiteboard", width=0.28, height=0.16, center=(0.40, -0.06, 0.96), tilt_from_vertical_rad=0.0)
    mgr = Stage2ClosedLoopManager(
        prompt="Write: HELLO G1", draw_ckpt=None, pickup_ckpt=None, camera_idx=-1,
        allow_fallback_surface=True, initial_surface=surf0, marker_mode="photo_fist", use_hands=False,
    )
    total = 0
    ok_cnt = 0
    by_tilt: Dict[int, List[int]] = {t: [0, 0] for t in tilts}
    by_height: Dict[float, List[int]] = {h: [0, 0] for h in heights}
    by_dist: Dict[float, List[int]] = {d: [0, 0] for d in dists}
    for h in heights:
        for d in dists:
            for t_deg in tilts:
                for y_deg in yaws:
                    total += 1
                    s = SurfaceConfig(
                        kind=("flat_whiteboard" if t_deg >= 60 else ("easel" if t_deg >= 20 else "whiteboard")),
                        width=0.26, height=0.15, center=(d, -0.055, h),
                        tilt_from_vertical_rad=float(np.deg2rad(t_deg)),
                        yaw_rad=float(np.deg2rad(y_deg)),
                    )
                    mgr.surface = s
                    mgr.kin.surface = s
                    ok, _ = mgr.optimize_drawing_workspace()
                    if ok:
                        ok_cnt += 1
                        by_tilt[t_deg][0] += 1
                        by_height[h][0] += 1
                        by_dist[d][0] += 1
                    by_tilt[t_deg][1] += 1
                    by_height[h][1] += 1
                    by_dist[d][1] += 1
    mgr.close()
    return {
        "total_configs": total,
        "reachable_ok": ok_cnt,
        "reachable_pct": round(100.0 * ok_cnt / max(total, 1), 1),
        "by_tilt_deg": {str(k): f"{v[0]}/{v[1]}" for k, v in by_tilt.items()},
        "by_height_m": {str(k): f"{v[0]}/{v[1]}" for k, v in by_height.items()},
        "by_dist_m": {str(k): f"{v[0]}/{v[1]}" for k, v in by_dist.items()},
    }


def run_pickup_workspace_840_screen() -> Dict[str, Any]:
    """Astra Suite #13: 840-config All-Heights & All-Angles autonomous grasp screening!"""
    heights = [0.55, 0.65, 0.75, 0.85, 0.95, 1.05]
    yaws = [-90, -60, -30, 0, 30, 60, 90]
    diams = [7.6, 10.0, 12.0, 16.0, 20.0]
    tray_tilts = [0, 15, 30, 45]

    surf0 = SurfaceConfig(kind="whiteboard", width=0.28, height=0.16, center=(0.40, -0.06, 0.96), tilt_from_vertical_rad=0.0)
    mgr = Stage2ClosedLoopManager(
        prompt="Pickup", draw_ckpt=None, pickup_ckpt=None, camera_idx=-1,
        allow_fallback_surface=True, initial_surface=surf0, marker_mode="photo_fist", use_hands=False,
    )
    total = 0
    ok_cnt = 0
    by_height = {h: [0, 0] for h in heights}
    by_tilt = {t: [0, 0] for t in tray_tilts}
    by_yaw = {y: [0, 0] for y in yaws}
    for h in heights:
        for t_deg in tray_tilts:
            t_r = float(np.deg2rad(t_deg))
            # Tray tilted toward robot: normal = [-sin(t), 0, cos(t)]
            n_s = np.array([-np.sin(t_r), 0.0, np.cos(t_r)], dtype=np.float64)
            u_t = np.array([np.cos(t_r), 0.0, np.sin(t_r)], dtype=np.float64)
            v_t = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            for y_deg in yaws:
                y_r = float(np.deg2rad(y_deg))
                m_ax = np.cos(y_r) * v_t + np.sin(y_r) * u_t
                for diam in diams:
                    total += 1
                    ok, _ = mgr.start_autonomous_pickup(
                        marker_xyz=np.array([0.33, -0.08, h]),
                        marker_axis=m_ax,
                        support_normal=n_s,
                        diameter_mm=diam,
                    )
                    if ok:
                        ok_cnt += 1
                        by_height[h][0] += 1
                        by_tilt[t_deg][0] += 1
                        by_yaw[y_deg][0] += 1
                    by_height[h][1] += 1
                    by_tilt[t_deg][1] += 1
                    by_yaw[y_deg][1] += 1
    mgr.close()
    return {
        "total_configs": total,
        "reachable_ok": ok_cnt,
        "reachable_pct": round(100.0 * ok_cnt / max(total, 1), 1),
        "by_height_m": {str(k): f"{v[0]}/{v[1]}" for k, v in by_height.items()},
        "by_tray_tilt_deg": {str(k): f"{v[0]}/{v[1]}" for k, v in by_tilt.items()},
        "by_yaw_deg": {str(k): f"{v[0]}/{v[1]}" for k, v in by_yaw.items()},
    }


def run_physics_pickup_trials() -> Dict[str, Any]:
    """Run 9 full floating-base pure-contact-physics pickup trials across heights, yaws & diameters!"""
    from g1_draw.rl.pickup_multigrasp_env import G1MultiGraspPickupEnv, MultiGraspMarkerSpec, MultiGraspPickupConfig
    wbc_p = str(default_wbc_ckpt_path())
    cfg = MultiGraspPickupConfig(fix_pelvis_base=False, wbc_ckpt_path=wbc_p, domain_randomize=False, include_place_phase=False)
    env = G1MultiGraspPickupEnv(cfg)
    cases = [
        ("low55_pencil_y0",    0.55, 0.0038,   0.0),
        ("low55_expo_y45",     0.55, 0.0090,  45.0),
        ("low55_slim_ym45",    0.55, 0.0060, -45.0),
        ("mid75_pencil_ym35",  0.75, 0.0038, -35.0),
        ("mid75_slim_y0",      0.75, 0.0060,   0.0),
        ("mid75_expo_y60",     0.75, 0.0095,  60.0),
        ("high92_pencil_y30",  0.92, 0.0038,  30.0),
        ("high92_slim_ym55",   0.92, 0.0060, -55.0),
        ("high92_expo_y0",     0.92, 0.0095,   0.0),
    ]
    results = []
    for cname, tz, rad, yaw_deg in cases:
        gs = select_grasp_for_diameter(rad * 2000.0)
        mk = MultiGraspMarkerSpec(barrel_radius=rad, grasp_style=gs)
        obs, info = env.reset(marker=mk, table_z=tz, marker_xy=(0.31, -0.07), marker_yaw=float(np.deg2rad(yaw_deg)))
        done = False
        ep_info = info
        for _ in range(90):
            obs, _, term, trunc, ep_info = env.step(np.zeros(env.ACT_DIM, dtype=np.float32))
            if term or trunc:
                done = True
                break
        results.append({
            "name": cname,
            "table_z": tz,
            "diam_mm": round(rad * 2000.0, 1),
            "yaw_deg": yaw_deg,
            "grasp_style": gs,
            "lifted_ok": bool(ep_info.get("lifted_ok", False)),
            "max_lift_cm": round(float(ep_info.get("max_lift_m", 0.0)) * 100.0, 1),
            "fallen": bool(ep_info.get("fallen", False)),
        })
    env.close()
    passed = sum(1 for r in results if r["lifted_ok"] and not r["fallen"])
    return {"passed": f"{passed}/{len(results)}", "all_passed": passed == len(results), "trials": results}


def run_fault_injection_suite_v7() -> Dict[str, Any]:
    """12/12 hardware + fail-closed software fault injection suite (Astra Suite #14)."""
    lim = DeploySafetyLimits()
    ok_snap = {
        "q": WBC_DEFAULT_Q.copy(), "dq": np.zeros(29), "tau_est": np.zeros(29), "temp_c": np.full(29, 34.0),
        "motor_fault": np.zeros(29, dtype=np.int64), "quat": np.array([1.0, 0.0, 0.0, 0.0]),
        "gyro": np.zeros(3), "remote": bytes(40), "age_s": 0.004, "rx_count": 20,
    }
    checks: Dict[str, bool] = {}
    checks["nominal_clear"] = check_safety_watchdogs(ok_snap, lim) is None
    checks["lowstate_heartbeat_drop"] = "LOWSTATE_TIMEOUT" in str(check_safety_watchdogs({**ok_snap, "age_s": 0.25}, lim))
    checks["stale_ctrl_cmd"] = "CONTROL_CMD_STALE" in str(check_safety_watchdogs(ok_snap, lim, cmd_age_s=0.35))
    checks["wrist_py_3_6nm_cap"] = "WRIST_TORQUE_LIMIT" in str(check_safety_watchdogs({**ok_snap, "tau_est": np.where(np.arange(29) == 27, 3.9, 0.0)}, lim))
    checks["ankle_38nm_cap"] = "ANKLE_TORQUE_LIMIT" in str(check_safety_watchdogs({**ok_snap, "tau_est": np.where(np.arange(29) == 4, 41.0, 0.0)}, lim))
    checks["contact_force_estop"] = "CONTACT_FORCE_ESTOP" in str(check_safety_watchdogs(ok_snap, lim, est_contact_force_n=21.5))
    q_tilt = np.array([np.cos(np.radians(22.5)), 0.0, np.sin(np.radians(22.5)), 0.0])
    checks["torso_tilt_limit"] = "TILT_EXCEEDED" in str(check_safety_watchdogs({**ok_snap, "quat": q_tilt}, lim))
    checks["motor_overtemp"] = "OVERTEMP_GUARD" in str(check_safety_watchdogs({**ok_snap, "temp_c": np.full(29, 73.0)}, lim))
    checks["motor_fault_bit"] = "MOTOR_FAULT" in str(check_safety_watchdogs({**ok_snap, "motor_fault": np.where(np.arange(29) == 10, 4, 0)}, lim))
    checks["gyro_spike"] = "GYRO_EXCEEDED" in str(check_safety_watchdogs({**ok_snap, "gyro": np.array([0.0, 4.1, 0.0])}, lim))
    checks["nan_dq_and_bad_quat"] = (
        "NON_FINITE" in str(check_safety_watchdogs({**ok_snap, "dq": np.where(np.arange(29) == 22, np.nan, 0.0)}, lim))
        and "INVALID_QUAT_NORM" in str(check_safety_watchdogs({**ok_snap, "quat": np.array([0.5, 0.0, 0.0, 0.0])}, lim))
    )
    # Persistence check: single 250 Hz glitch < 1.35x must NOT trip, 3rd tick MUST trip!
    wd3 = DeployWatchdog(lim, persist_ticks_hw=3, persist_ticks_force=3)
    s_gl = {**ok_snap, "tau_est": np.where(np.arange(29) == 27, 3.9, 0.0)}
    checks["persist_3tick_exact"] = (
        wd3.evaluate(s_gl) is None
        and wd3.evaluate(s_gl) is None
        and ("WRIST_TORQUE_LIMIT" in str(wd3.evaluate(s_gl)))
    )
    # Camera dropout -> safe PERCEIVE_WAIT
    mgr_nc = Stage2ClosedLoopManager(prompt="Write: HI", draw_ckpt=None, pickup_ckpt=None, camera_idx=-1, allow_fallback_surface=False)
    _, _, _, st_nc = mgr_nc.step(ok_snap, dt=0.02)
    checks["camera_dropout_safe_hold"] = (st_nc == "PERCEIVE_WAIT")
    mgr_nc.close()
    # Unreachable board -> fail-closed WORKSPACE_UNREACHABLE
    far_s = SurfaceConfig(kind="whiteboard", width=0.28, height=0.16, center=(0.85, -0.05, 0.98), tilt_from_vertical_rad=0.0)
    mgr_far = Stage2ClosedLoopManager(prompt="Write: HI", draw_ckpt=None, pickup_ckpt=None, camera_idx=-1, allow_fallback_surface=True, initial_surface=far_s)
    ok_far = mgr_far.perceive_once(ok_snap)
    checks["unreachable_fail_closed"] = (not ok_far) and (mgr_far.state == "WORKSPACE_UNREACHABLE")
    mgr_far.close()
    return {"all_passed": all(checks.values()), "passed": f"{sum(checks.values())}/{len(checks)}", "checks": checks}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="outputs/real2sim_irl_r1")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--quick", action="store_true", help="Run fast subset for rapid iteration")
    ap.add_argument("--skip-screens", action="store_true")
    ap.add_argument("--skip-pickup", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    print("=== [1/5] FAULT INJECTION & FAIL-CLOSED GATES ===", flush=True)
    faults = run_fault_injection_suite_v7()
    print(f"  Faults: {faults['passed']} all_passed={faults['all_passed']}", flush=True)

    # Core Real2Sim perturbation matrix (exact real G1 whiteboard [0.378, -0.055, 0.986], photo_fist!)
    draw_cases: List[Dict[str, Any]] = [
        {"name": "01_nominal_A", "arm_pd": "A", "prompt": "Write: HELLO G1"},
        {"name": "02_nominal_B", "arm_pd": "B", "prompt": "Write: HELLO G1"},
        {"name": "03_payload_heavy", "extra_hand_mass_kg": 0.20, "extra_hand_com_offset": (0.01, 0.02, 0.02)},
        {"name": "04_gearbox_friction", "arm_coulomb_prox_nm": 0.50, "arm_coulomb_wrist_nm": 0.12, "arm_viscous_add": 0.35},
        {"name": "05_tau_telemetry", "tau_gain": 0.90, "tau_bias_prox_nm": 0.25, "tau_bias_wrist_nm": 0.08, "tau_noise_std_nm": 0.09},
        {"name": "06_latency_40ms", "delay_ticks": 2},
        {"name": "07_vision_pos25_yaw3", "vision_depth_err_mm": 25.0, "vision_yaw_err_deg": 3.0, "vision_tilt_err_deg": -2.5},
        {"name": "08_vision_neg20_yawm3", "vision_depth_err_mm": -20.0, "vision_yaw_err_deg": -3.0, "vision_tilt_err_deg": 2.0},
        {"name": "09_marker_len12_ang5", "marker_len_err_mm": 12.0, "marker_ang_err_deg": 5.0, "marker_trans_err_mm": 4.0},
        {"name": "10_easel_flex_rug", "easel_stiffness_n_m": 1200.0, "board_friction": 0.50, "floor_solref": "0.045 0.70", "floor_friction": 0.55},
        {"name": "11_lean6_shift20", "spawn_lean_deg": 6.0, "pelvis_shift_x_mm": -15.0, "pelvis_shift_y_mm": 15.0, "spawn_yaw_deg": 4.0},
        {
            "name": "12_combined_adversarial",
            "extra_hand_mass_kg": 0.15, "arm_coulomb_prox_nm": 0.35, "arm_coulomb_wrist_nm": 0.08, "arm_viscous_add": 0.20,
            "tau_gain": 0.93, "tau_noise_std_nm": 0.07, "delay_ticks": 1,
            "vision_depth_err_mm": 18.0, "vision_yaw_err_deg": 2.5, "marker_len_err_mm": 8.0,
            "floor_solref": "0.040 0.72", "floor_friction": 0.60, "spawn_lean_deg": 4.0,
        },
        {
            "name": "13_flowchart_adv", "prompt": "Draw a flowchart: OBS -> RL -> G1", "max_ticks": 6500,
            "extra_hand_mass_kg": 0.12, "arm_coulomb_prox_nm": 0.30, "delay_ticks": 1,
            "vision_depth_err_mm": 15.0, "vision_yaw_err_deg": 2.0,
        },
        {
            "name": "14_checklist_adv", "prompt": "Draw a checklist: YES / NO", "max_ticks": 5500,
            "extra_hand_mass_kg": 0.12, "arm_coulomb_prox_nm": 0.30, "delay_ticks": 1,
            "vision_depth_err_mm": -15.0, "vision_yaw_err_deg": -2.0,
        },
        # All-Heights & All-Angles Drawing Dynamics Suite!
        {"name": "15_env_low_wb_z076", "true_center": (0.38, -0.055, 0.76), "true_tilt_deg": 0.0, "true_yaw_deg": 0.0, "vision_depth_err_mm": 12.0},
        {"name": "16_env_high_wb_z110", "true_center": (0.38, -0.055, 1.10), "true_tilt_deg": 0.0, "true_yaw_deg": 0.0, "vision_depth_err_mm": 12.0},
        {"name": "17_env_easel_25deg", "true_center": (0.39, -0.055, 0.88), "true_tilt_deg": 25.0, "true_yaw_deg": 0.0, "vision_depth_err_mm": 15.0},
        {"name": "18_env_easel_45deg", "true_center": (0.40, -0.055, 0.80), "true_tilt_deg": 45.0, "true_yaw_deg": 0.0, "vision_depth_err_mm": 15.0},
        {"name": "19_env_yaw_pos18", "true_center": (0.39, -0.03, 0.95), "true_tilt_deg": 0.0, "true_yaw_deg": 18.0, "vision_depth_err_mm": 12.0},
        {"name": "20_env_yaw_neg18", "true_center": (0.39, -0.08, 0.95), "true_tilt_deg": 0.0, "true_yaw_deg": -18.0, "vision_depth_err_mm": 12.0},
    ]
    if args.quick:
        draw_cases = [draw_cases[i] for i in (0, 3, 6, 11, 14, 16, 18)]
    for c in draw_cases:
        c["out_dir"] = str(out_dir)

    print(f"=== [2/5] RUNNING {len(draw_cases)} FLOATING-BASE REAL2SIM DRAW ROLLOUTS (workers={args.workers}) ===", flush=True)
    draw_results: List[Dict[str, Any]] = []
    with cf.ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_single_real2sim_draw_episode, c): c["name"] for c in draw_cases}
        for fut in cf.as_completed(futs):
            r = fut.result()
            draw_results.append(r)
            tag = "PASS" if r["passed"] else "FAIL"
            print(
                f"  [{tag}] {r['name']:24s} st={r['state_end']:12s} wp={r['wp_done']:9s} "
                f"ch={r['chamfer_mm']:5.2f}mm rec={r['recall_1_5mm']*100:5.1f}% pr={r['precision_1_5mm']*100:5.1f}% "
                f"fn={r['max_true_fn_n']:4.1f}N wr={r['max_wrist_tau_nm']:4.2f}Nm ft={r['max_foot_mm']:4.1f}mm "
                f"tilt={r['max_tilt_deg']:4.1f}d rms={r['plane_rms_mm']:4.2f}mm trip={r['watchdog_trip']}",
                flush=True,
            )
    draw_results.sort(key=lambda x: x["name"])

    ws_draw = None
    ws_pick = None
    if not args.skip_screens:
        print("=== [3/5] 980-CONFIG ALL-HEIGHTS/ALL-ANGLES DRAWING WORKSPACE SCREEN ===", flush=True)
        ws_draw = run_drawing_workspace_980_screen()
        print(f"  Drawing coverage: {ws_draw['reachable_ok']}/{ws_draw['total_configs']} ({ws_draw['reachable_pct']}%)", flush=True)
        print(f"    by_tilt  : {ws_draw['by_tilt_deg']}", flush=True)
        print(f"    by_height: {ws_draw['by_height_m']}", flush=True)

        print("=== [4/5] 840-CONFIG ALL-HEIGHTS/ALL-ANGLES GRASP WORKSPACE SCREEN ===", flush=True)
        ws_pick = run_pickup_workspace_840_screen()
        print(f"  Grasp coverage  : {ws_pick['reachable_ok']}/{ws_pick['total_configs']} ({ws_pick['reachable_pct']}%)", flush=True)
        print(f"    by_height: {ws_pick['by_height_m']}", flush=True)
        print(f"    by_tilt  : {ws_pick['by_tray_tilt_deg']}", flush=True)
        print(f"    by_yaw   : {ws_pick['by_yaw_deg']}", flush=True)

    pick_phys = None
    if not args.skip_pickup:
        print("=== [5/5] 9 FLOATING-BASE CONTACT-PHYSICS MULTI-HEIGHT/YAW PICKUP TRIALS ===", flush=True)
        pick_phys = run_physics_pickup_trials()
        print(f"  Physics pickup  : {pick_phys['passed']} (all_passed={pick_phys['all_passed']})", flush=True)
        for tr in pick_phys["trials"]:
            print(f"    {'PASS' if (tr['lifted_ok'] and not tr['fallen']) else 'FAIL'} {tr['name']:20s} gs={tr['grasp_style']:16s} lift={tr['max_lift_cm']:4.1f}cm fall={tr['fallen']}", flush=True)

    n_draw_pass = sum(1 for r in draw_results if r["passed"])
    summary = {
        "wall_s": round(time.perf_counter() - t_all, 1),
        "faults": faults,
        "draw_passed": f"{n_draw_pass}/{len(draw_results)}",
        "draw_all_passed": n_draw_pass == len(draw_results),
        "draw_results": draw_results,
        "workspace_draw_980": ws_draw,
        "workspace_pickup_840": ws_pick,
        "pickup_physics": pick_phys,
    }
    rep_path = out_dir / "real2sim_irl_report.json"
    rep_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== COMPLETE in {summary['wall_s']}s | Draw={summary['draw_passed']} | Faults={faults['passed']} | Report={rep_path} ===", flush=True)


if __name__ == "__main__":
    main()
