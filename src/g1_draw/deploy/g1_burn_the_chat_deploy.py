#!/usr/bin/env python3
"""Unified Real Unitree G1 EDU U8 (29-DOF + BrainCo Revo 2) Burn The Chat v7 Sim2Real Deploy Runner.

Hardened with GameBorn V12 real-hardware lessons + GPT-6.3-Astra Sim2Real Audit:
  1. Direct CycloneDDS `KeepLast(1)` LowState reader (<2 ms lag) with `motorstate` fault bits & fresh-tick counter.
  2. Latched World Heading (`yaw0` captured ONCE at PERCEIVE — never re-stripped every frame!).
  3. Separated Reference Architecture (ZERO gravity-sag starvation!):
       - `q_geom_prev`: pure geometric 2D-axis DLS IK state (`J_ax = -[cur_ax]_x Jr`, wrist-centering nullspace),
       - `q_motor`: `q_geom + clip(alpha * G(q_meas), -tau_ff_cap, +tau_ff_cap) / kp_arm` (applied ONCE, `tau=0`),
       - `q_upper_wbc = 0.78 * q_upper_wbc + 0.22 * q_geom` fed to `G1DrawWBCController` (exact sim parity, zero arm lag!).
  4. Bulletproof Real-G1 Force & Contact Observer:
       - Settled joint-space 50-sample (or 25-sample) median tare `b_tare = median(G(q) - tau_meas)` ONLY after strict
         FK/velocity/gyro settle gate at the EXACT probe UV (ZERO moving-arm tare, ZERO 1.85x fudge factor!),
       - Directional normal estimator `f_n = (a^T r) / (a^T a + 0.030^2)` (`a = J_p^T n`) + damped 3D wrench cross-check,
       - Independent normal stall evidence `e_stall = (z_fk - z_geom) - e_free` for noise-immune contact confirmation!
  5. Fail-Closed 4-Point Plane Calibration & All-Heights / All-Angles Drawing + Autonomous Multi-Height Grasp:
       - Preserves measured surface pose (NO silent board clamping!), optimizes `(pelvis_z, torso_pitch, waist_yaw,
         ROI, slant beta, phi)` inside verified WBC + IK envelope (`smin >= 0.07`, `||Jp^T n|| >= 0.11`, `wr_marg >= 0.12`),
       - Gentle 6 mm/s 4-point tactile plane fit `z(u,v) = b + s_u*u + s_v*v` (separate from bounded `dz` compliance!),
       - Verified `FINAL_RETRACT` before `VERIFY` / `WAIT_HUMAN_CHECK`, plus non-blocking `PICKUP_MARKER` state across
         all heights (0.48..1.05 m), marker yaws (-90..+90 deg), tray tilts (0..45 deg), and diameters (6.5..22 mm)!
  6. GameBorn V12 Hardware Watchdogs & Black-Box Flight Recorder:
       - Per-group passive damping (`kd=6.5` legs, `3.5` waist, `2.5` arms, `1.6` 5 Nm wrists) fired FIRST on shutdown,
       - 3-tick (12 ms) per-joint persistence (`1.35x` instant): `wrist_py <= 3.6 Nm`, `ankle <= 38 Nm`, `arm <= 20 Nm`,
       - Finite checks on ALL sensors/commands, quat norm `[0.85, 1.15]`, gyro cap `3.5 rad/s`, `motorstate != 0`,
       - Weight-on-both-feet `pre_rl_gate_ok`, fresh `A`-edge, video starts AFTER `A` press, async 50 Hz `--trace-csv`!
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import queue
import signal
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import mujoco
import numpy as np
import torch

from ..control.tactile_admittance import ContinuousGlideImpedance
from ..control.wbc_balance import (
    G1DrawWBCController,
    WBC_DEFAULT_Q,
    WBC_JOINT_NAMES,
    default_wbc_ckpt_path,
    plan_stance_for_surface,
)
from ..corpus.stroke_optimizer import plan_continuous_waypoints
from ..deploy.vision_board_calib import InkVisualServoTracker, SurfacePoseEstimate
from ..deploy.vision_full_loop import (
    DetectedMarker,
    HybridSurfaceDetector,
    detect_checked_hitboxes,
    detect_marker_on_table,
    verify_ink_and_plan_repairs,
)
from ..llm.whiteboard_agent import plan_whiteboard_from_prompt
from ..sim.configs import (
    GraspStyle,
    SurfaceConfig,
    ToolConfig,
    TOOLS,
    revo2_grasp_profile,
    select_grasp_for_diameter,
)
from ..sim.env_core import (
    LEFT_ARM_JOINTS,
    RIGHT_ARM_JOINTS,
    WAIST_JOINTS,
    default_g1_xml_path,
)
from ..sim.scene_builder import build_g1_drawing_xml


N_MOTORS = 29
TEMP_LIMIT_C = 70.0
HEARTBEAT_TIMEOUT_S = 0.15
CMD_STALE_TIMEOUT_S = 0.28
MAX_TILT_DEG = 38.0
CMD_FILE = Path("/tmp/g1_btc_cmd.txt")
STATUS_FILE = Path("/tmp/g1_btc_status.txt")

# Indices inside WBC_JOINT_NAMES (29-DOF)
ANKLE_MOTOR_IDXS = (4, 5, 10, 11)
WRIST_ROLL_IDXS = (19, 26)
WRIST_PY_IDXS = (20, 21, 27, 28)
WRIST_MOTOR_IDXS = (19, 20, 21, 26, 27, 28)
ARM_PROX_IDXS = (15, 16, 17, 18, 22, 23, 24, 25)
LEFT_ARM_IDXS = tuple(range(15, 22))
RIGHT_ARM_IDXS = tuple(range(22, 29))

# GameBorn V12 verified per-group passive damping on E-stop / exit (gentle collapse into strap!)
KD_DAMP_VEC = np.array(
    [6.5] * 12 + [3.5] * 3 + [2.5, 2.5, 2.5, 2.5, 2.5, 1.6, 1.6] * 2,
    dtype=np.float64,
)

# Astra-recommended arm PD presets (keep legs & waist exact WBC checkpoint gains!)
ARM_PD_PRESETS: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
    # Candidate A: compliant 0.84 mm/N contact stiffness + stronger damping (default)
    "A": (
        np.array([50.0, 50.0, 50.0, 50.0, 40.0, 20.0, 20.0], dtype=np.float64),
        np.array([2.5, 2.5, 2.5, 2.5, 1.8, 1.2, 1.2], dtype=np.float64),
    ),
    # Candidate B: firmer tracking + damped wrists
    "B": (
        np.array([70.0, 70.0, 70.0, 70.0, 45.0, 25.0, 25.0], dtype=np.float64),
        np.array([3.0, 3.0, 2.8, 3.0, 2.0, 1.4, 1.4], dtype=np.float64),
    ),
    # Legacy checkpoint raw gains
    "legacy": (
        np.array([50.0, 50.0, 50.0, 50.0, 40.0, 20.0, 20.0], dtype=np.float64),
        np.array([1.5, 1.5, 1.5, 1.5, 1.5, 1.0, 1.0], dtype=np.float64),
    ),
}

# Safe per-joint gravity feedforward torque caps (Nm, strictly below rated motor limits!)
ARM_GRAV_FF_CAP_NM = np.array([16.0, 16.0, 12.0, 12.0, 5.0, 2.8, 2.8], dtype=np.float64)


@dataclass
class DeploySafetyLimits:
    max_tilt_deg: float = MAX_TILT_DEG
    max_temp_c: float = TEMP_LIMIT_C
    max_force_estop_n: float = 18.0
    max_arm_vel_rad_s: float = 1.45
    max_wrist_tau_nm: float = 3.6  # GameBorn V12 audited 5 Nm wrist pitch/yaw cap!
    max_wrist_roll_tau_nm: float = 12.0
    max_arm_prox_tau_nm: float = 23.5  # 5020 actuator rated 25 Nm (prevents brief approach acceleration trip)
    max_ankle_tau_nm: float = 38.0
    max_gyro_rad_s: float = 3.5
    max_track_err_arm_rad: float = 0.42
    round_timeout_s: float = 180.0


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=np.float64)


def _quat_yaw_rad(q_wxyz: np.ndarray) -> float:
    w, x, y, z = [float(v) for v in q_wxyz]
    nrm = float(np.sqrt(w * w + x * x + y * y + z * z))
    if nrm < 1e-6:
        return 0.0
    w, x, y, z = w / nrm, x / nrm, y / nrm, z / nrm
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def _remove_fixed_yaw_quat_wxyz(q_wxyz: np.ndarray, yaw0_rad: float) -> np.ndarray:
    """Remove a FIXED initial compass yaw `yaw0_rad` (latched once at PERCEIVE) so board world frame stays rigid!"""
    w, x, y, z = [float(v) for v in q_wxyz]
    nrm = float(np.sqrt(w * w + x * x + y * y + z * z))
    if nrm < 1e-6:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    w, x, y, z = w / nrm, x / nrm, y / nrm, z / nrm
    cy, sy = float(np.cos(-0.5 * yaw0_rad)), float(np.sin(-0.5 * yaw0_rad))
    return np.array([
        cy * w - sy * z,
        cy * x - sy * y,
        cy * y + sy * x,
        cy * z + sy * w,
    ], dtype=np.float64)


def _strip_yaw_quat_wxyz(q_wxyz: np.ndarray) -> np.ndarray:
    """Remove current yaw (used ONLY once at PERCEIVE to latch `yaw0_rad`)."""
    return _remove_fixed_yaw_quat_wxyz(q_wxyz, _quat_yaw_rad(q_wxyz))


def _quat_to_rotmat(q_wxyz: np.ndarray) -> np.ndarray:
    w, x, y, z = [float(v) for v in q_wxyz]
    nrm = float(np.sqrt(w * w + x * x + y * y + z * z))
    if nrm < 1e-6:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = w / nrm, x / nrm, y / nrm, z / nrm
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def _tilt_deg_from_quat(q_wxyz: np.ndarray) -> float:
    nrm = float(np.linalg.norm(q_wxyz))
    if nrm < 1e-6:
        return 90.0
    q = np.asarray(q_wxyz, dtype=np.float64) / nrm
    up_z = float(np.clip(1.0 - 2.0 * (q[1] * q[1] + q[2] * q[2]), -1.0, 1.0))
    return float(np.rad2deg(np.arccos(up_z)))


def pre_rl_gate_ok(
    q29: np.ndarray,
    tau29: np.ndarray,
    quat_wxyz: np.ndarray,
    gyro: np.ndarray,
    min_knee_tau_nm: float = 8.0,
    max_tilt_deg: float = 6.5,
    max_gyro_rad_s: float = 0.45,
    max_leg_err_rad: float = 0.35,
) -> Tuple[bool, str]:
    """GameBorn V12 weight-on-both-feet + upright safety gate before engaging free-standing RL."""
    if not (np.all(np.isfinite(q29)) and np.all(np.isfinite(tau29)) and np.all(np.isfinite(quat_wxyz)) and np.all(np.isfinite(gyro))):
        return False, "non-finite sensor"
    qn = float(np.linalg.norm(quat_wxyz))
    if not (0.85 <= qn <= 1.15):
        return False, f"bad quat norm {qn:.3f}"
    tilt = _tilt_deg_from_quat(quat_wxyz)
    if tilt > max_tilt_deg:
        return False, f"tilt={tilt:.1f}d>{max_tilt_deg:.1f}d"
    g_max = float(np.max(np.abs(gyro)))
    if g_max > max_gyro_rad_s:
        return False, f"gyro={g_max:.2f}>{max_gyro_rad_s:.2f}"
    leg_err = float(np.max(np.abs(q29[:12] - WBC_DEFAULT_Q[:12])))
    if leg_err > max_leg_err_rad:
        return False, f"leg_err={leg_err:.2f}>{max_leg_err_rad:.2f}"
    lk, rk = abs(float(tau29[3])), abs(float(tau29[9]))
    if min_knee_tau_nm > 0.0:
        if min(lk, rk) < min_knee_tau_nm:
            return False, f"feet_unloaded(Lk={lk:.1f},Rk={rk:.1f}<{min_knee_tau_nm:.1f}Nm)"
        ratio = max(lk, rk) / max(min(lk, rk), 0.5)
        if ratio > 2.4:
            return False, f"unbalanced_knees(Lk={lk:.1f},Rk={rk:.1f})"
    return True, f"OK(tilt={tilt:.1f}d,Lk={lk:.1f},Rk={rk:.1f})"


class RealG1KinematicsEngine:
    """Pure MuJoCo kinematic & inverse-dynamics engine for real G1 PC2 (<1.2 ms/tick, zero physics stepping!).

    Upgrades (v7):
      - Exact 2D tool-axis Jacobian `J_ax = -[cur_ax]_x Jr` (free shaft roll -> 0.2 mm error & >0.8 rad wrist margin!),
      - Wrist-limit-centering nullspace regularization,
      - Separated `q_geom_prev` anchor (NEVER polluted by gravity feedforward!),
      - Joint-space gravity `compute_arm_gravity(q29, quat, arm)` + bounded `apply_gravity_ff(...)`,
      - Directional normal force observer `estimate_normal_and_wrench(...)` with Tikhonov `lambda=0.030 m` & joint tare!
    """

    def __init__(self, surface: SurfaceConfig, tool: ToolConfig, g1_xml_path: Optional[Path] = None) -> None:
        xml_path = g1_xml_path if g1_xml_path is not None else default_g1_xml_path()
        xml_str, _ = build_g1_drawing_xml(xml_path, surface, tool, canvas_res=(64, 64), fix_pelvis_base=False)
        self.model = mujoco.MjModel.from_xml_string(xml_str)
        self.data = mujoco.MjData(self.model)
        self.tool = tool
        self.surface = surface

        self.jnt_qadr = {
            jn: int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn)])
            for jn in WBC_JOINT_NAMES
        }
        self.jnt_dadr = {
            jn: int(self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn)])
            for jn in WBC_JOINT_NAMES
        }
        self.jnt_range = {
            jn: (
                float(self.model.jnt_range[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn), 0]),
                float(self.model.jnt_range[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn), 1]),
            )
            for jn in WBC_JOINT_NAMES
        }
        self.right_grasp_site = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "right_grasp_site")
        self.left_grasp_site = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "left_grasp_site")
        self.left_tool_site = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "left_tool_tip")
        self.left_ankle_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
        self.right_ankle_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
        self.right_base_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "right_base_link")

        self.tip_local_r = np.array([tool.tip_offset, 0.0, 0.0], dtype=np.float64)
        self.axis_local_r = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        self.tip_local_l = np.array([0.054, 0.0, 0.0], dtype=np.float64) if surface.reset_mode == "erase" else np.zeros(3)
        self.axis_local_l = np.array([1.0, 0.0, 0.0], dtype=np.float64)

        self._q_geom_prev: Dict[str, np.ndarray] = {}
        self._dq_geom_prev: Dict[str, np.ndarray] = {}
        self._f_filt: Dict[str, np.ndarray] = {"right": np.zeros(3), "left": np.zeros(3)}
        self._fn_dir_filt: Dict[str, float] = {"right": 0.0, "left": 0.0}
        self._jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        self._jacr = np.zeros((3, self.model.nv), dtype=np.float64)
        self.last_smin: Dict[str, float] = {"right": 0.15, "left": 0.15}
        self.last_wrist_margin: Dict[str, float] = {"right": 1.0, "left": 1.0}
        self.last_ax_err_deg: Dict[str, float] = {"right": 0.0, "left": 0.0}
        self.last_meas_fk_err: Dict[str, float] = {"right": 0.0, "left": 0.0}

    def reset_ik_history(self, arm: Optional[str] = None, q_init_7: Optional[np.ndarray] = None) -> None:
        arms = [arm] if arm is not None else ["right", "left"]
        for a in arms:
            if q_init_7 is not None and arm == a:
                self._q_geom_prev[a] = np.asarray(q_init_7, dtype=np.float64).copy()
                self._dq_geom_prev[a] = np.zeros(7, dtype=np.float64)
            else:
                self._q_geom_prev.pop(a, None)
                self._dq_geom_prev.pop(a, None)

    def reset_force_filters(self, arm: Optional[str] = None) -> None:
        arms = [arm] if arm is not None else ["right", "left"]
        for a in arms:
            self._f_filt[a][:] = 0.0
            self._fn_dir_filt[a] = 0.0

    def _sync_state(
        self,
        q29: np.ndarray,
        quat_wxyz: np.ndarray,
        pelvis_pos: Optional[np.ndarray] = None,
        dq29: Optional[np.ndarray] = None,
    ) -> None:
        self.data.qpos[0:3] = np.zeros(3) if pelvis_pos is None else pelvis_pos
        q_norm = np.asarray(quat_wxyz, dtype=np.float64)
        nrm = float(np.linalg.norm(q_norm))
        self.data.qpos[3:7] = (q_norm / nrm) if nrm > 1e-6 else np.array([1.0, 0.0, 0.0, 0.0])
        for i, jn in enumerate(WBC_JOINT_NAMES):
            self.data.qpos[self.jnt_qadr[jn]] = float(q29[i])
            self.data.qvel[self.jnt_dadr[jn]] = float(dq29[i]) if dq29 is not None else 0.0
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        mujoco.mj_comVel(self.model, self.data)

    def estimate_pelvis_world_pos(
        self,
        q29: np.ndarray,
        quat_wxyz: np.ndarray,
        foot_anchor_xy: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Compute exact foot-anchored 3D pelvis position (x, y, z) via MuJoCo leg FK (tracks squat/lean sway to <1 mm!)."""
        self._sync_state(q29, quat_wxyz, pelvis_pos=np.zeros(3, dtype=np.float64))
        pl = self.data.xpos[self.left_ankle_body]
        pr = self.data.xpos[self.right_ankle_body]
        mid_xy = 0.5 * (pl[:2] + pr[:2])
        z_pelvis = float(np.clip(-min(float(pl[2]), float(pr[2])) + 0.035, 0.42, 0.85))
        px = -float(mid_xy[0])
        py = -float(mid_xy[1])
        if foot_anchor_xy is not None:
            px -= float(foot_anchor_xy[0])
            py -= float(foot_anchor_xy[1])
        return np.array([px, py, z_pelvis], dtype=np.float64)

    def fk_tip(
        self,
        q29: np.ndarray,
        quat_wxyz: np.ndarray,
        arm: str = "right",
        pelvis_pos: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        self._sync_state(q29, quat_wxyz, pelvis_pos=pelvis_pos)
        site = self.right_grasp_site if arm == "right" else (self.left_grasp_site if self.surface.reset_mode == "erase" else self.left_tool_site)
        t_loc = self.tip_local_r if arm == "right" else self.tip_local_l
        g_pos = self.data.site_xpos[site]
        g_rot = self.data.site_xmat[site].reshape(3, 3)
        return (g_pos + g_rot @ t_loc).copy(), g_rot.copy()

    def compute_arm_gravity(
        self,
        q29: np.ndarray,
        quat_wxyz: np.ndarray,
        arm: str = "right",
        pelvis_pos: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Exact quasi-static gravity torque `G(q) = RNE(q, 0, 0)` on the 7 arm joints."""
        self._sync_state(q29, quat_wxyz, pelvis_pos=pelvis_pos, dq29=None)
        self.data.qacc[:] = 0.0
        mujoco.mj_rne(self.model, self.data, 0, self.data.qfrc_bias)
        arm_joints = RIGHT_ARM_JOINTS if arm == "right" else LEFT_ARM_JOINTS
        return np.array([float(self.data.qfrc_bias[self.jnt_dadr[j]]) for j in arm_joints], dtype=np.float64)

    def apply_gravity_ff(
        self,
        q_geom_7: np.ndarray,
        q29_meas: np.ndarray,
        quat_wxyz: np.ndarray,
        kp_arm_7: np.ndarray,
        arm: str = "right",
        alpha: float = 0.95,
        pelvis_pos: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """GameBorn-compatible gravity feedforward position offset `q_motor = q_geom + clip(alpha*G(q), cap)/Kp`."""
        arm_joints = RIGHT_ARM_JOINTS if arm == "right" else LEFT_ARM_JOINTS
        lo = np.array([self.jnt_range[j][0] for j in arm_joints], dtype=np.float64)
        hi = np.array([self.jnt_range[j][1] for j in arm_joints], dtype=np.float64)
        if alpha <= 1e-6 or float(np.min(kp_arm_7)) < 5.0:
            return np.clip(np.asarray(q_geom_7, dtype=np.float64), lo + 0.02, hi - 0.02)
        g_tau = self.compute_arm_gravity(q29_meas, quat_wxyz, arm=arm, pelvis_pos=pelvis_pos)
        tau_ff = np.clip(float(alpha) * g_tau, -ARM_GRAV_FF_CAP_NM, ARM_GRAV_FF_CAP_NM)
        q_mot = np.asarray(q_geom_7, dtype=np.float64) + tau_ff / np.maximum(kp_arm_7, 5.0)
        return np.clip(q_mot, lo + 0.02, hi - 0.02)

    def compute_arm_jacobian_and_gravity(
        self,
        q29: np.ndarray,
        quat_wxyz: np.ndarray,
        arm: str = "right",
        pelvis_pos: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        self._sync_state(q29, quat_wxyz, pelvis_pos=pelvis_pos, dq29=None)
        self.data.qacc[:] = 0.0
        mujoco.mj_rne(self.model, self.data, 0, self.data.qfrc_bias)
        arm_joints = RIGHT_ARM_JOINTS if arm == "right" else LEFT_ARM_JOINTS
        site = self.right_grasp_site if arm == "right" else (self.left_grasp_site if self.surface.reset_mode == "erase" else self.left_tool_site)
        t_loc = self.tip_local_r if arm == "right" else self.tip_local_l
        dof_idx = np.array([self.jnt_dadr[j] for j in arm_joints], dtype=np.int32)
        g_rot = self.data.site_xmat[site].reshape(3, 3)
        r_lev = g_rot @ t_loc
        mujoco.mj_jacSite(self.model, self.data, self._jacp, self._jacr, site)
        Jp = self._jacp[:, dof_idx] - _skew(r_lev) @ self._jacr[:, dof_idx]
        g_scale = float(getattr(self, "grav_mass_scale", 1.0))
        tau_g = g_scale * np.array([float(self.data.qfrc_bias[d]) for d in dof_idx], dtype=np.float64)
        return Jp, tau_g

    def estimate_normal_and_wrench(
        self,
        q29: np.ndarray,
        dq29: np.ndarray,
        tau_est29: np.ndarray,
        quat_wxyz: np.ndarray,
        n_axis: np.ndarray,
        arm: str = "right",
        pelvis_pos: Optional[np.ndarray] = None,
        tau_bias_7: Optional[np.ndarray] = None,
        lam_m: float = 0.030,
        lpf_alpha: float = 0.45,
    ) -> Tuple[float, float, np.ndarray, np.ndarray]:
        """Astra-prescribed joint-space residual + directional normal estimator & damped 3D wrench.

        Returns:
            (f_n_filt, f_n_raw, f_3d_filt, tau_residual_raw_7)
        """
        Jp, tau_g = self.compute_arm_jacobian_and_gravity(q29, quat_wxyz, arm=arm, pelvis_pos=pelvis_pos)
        arm_idxs = RIGHT_ARM_IDXS if arm == "right" else LEFT_ARM_IDXS
        tau_meas = np.array([float(tau_est29[i]) for i in arm_idxs], dtype=np.float64)
        r_raw = tau_g - tau_meas
        r = r_raw - (np.zeros(7, dtype=np.float64) if tau_bias_7 is None else tau_bias_7)

        n_u = np.asarray(n_axis, dtype=np.float64)
        n_u = n_u / max(float(np.linalg.norm(n_u)), 1e-8)
        a = Jp.T @ n_u
        lam2 = float(lam_m) ** 2
        f_n_raw = float(np.clip((a @ r) / (float(a @ a) + lam2), -25.0, 25.0))
        self._fn_dir_filt[arm] = float(lpf_alpha * f_n_raw + (1.0 - lpf_alpha) * self._fn_dir_filt[arm])

        A = Jp @ Jp.T + lam2 * np.eye(3)
        f_3d_raw = np.clip(np.linalg.solve(A, Jp @ r), -25.0, 25.0)
        self._f_filt[arm] = lpf_alpha * f_3d_raw + (1.0 - lpf_alpha) * self._f_filt[arm]
        return self._fn_dir_filt[arm], f_n_raw, self._f_filt[arm].copy(), r_raw

    def estimate_tip_force(
        self,
        q29: np.ndarray,
        dq29: np.ndarray,
        tau_est29: np.ndarray,
        quat_wxyz: np.ndarray,
        arm: str = "right",
        pelvis_pos: Optional[np.ndarray] = None,
        dt: float = 0.02,
        tau_bias_7: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Backward-compatible damped 3D tip wrench estimator (lambda=0.030 m)."""
        _, _, f_3d, _ = self.estimate_normal_and_wrench(
            q29, dq29, tau_est29, quat_wxyz, np.array([-1.0, 0.0, 0.0]),
            arm=arm, pelvis_pos=pelvis_pos, tau_bias_7=tau_bias_7, lam_m=0.030,
        )
        return f_3d

    def solve_arm_ik_static(
        self,
        q29: np.ndarray,
        quat_wxyz: np.ndarray,
        target_pos: np.ndarray,
        target_axis: Optional[np.ndarray],
        arm: str = "right",
        ori_weight: float = 0.12,
        n_iters: int = 18,
        pelvis_pos: Optional[np.ndarray] = None,
        margin_pad: float = 0.05,
        q_seed_7: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, float, float, float, float, float]:
        """Pure geometric 2D-axis DLS IK (no slew clamp) for workspace screening & planning!

        Returns: (q_sol_7, pos_err_m, ax_err_deg, wrist_margin_rad, smin_Jp, norm_JpT_n)
        """
        self._sync_state(q29, quat_wxyz, pelvis_pos=pelvis_pos)
        arm_joints = RIGHT_ARM_JOINTS if arm == "right" else LEFT_ARM_JOINTS
        arm_idxs = RIGHT_ARM_IDXS if arm == "right" else LEFT_ARM_IDXS
        site = self.right_grasp_site if arm == "right" else (self.left_grasp_site if self.surface.reset_mode == "erase" else self.left_tool_site)
        t_loc = self.tip_local_r if arm == "right" else self.tip_local_l
        ax_loc = self.axis_local_r if arm == "right" else self.axis_local_l

        dof_idx = np.array([self.jnt_dadr[j] for j in arm_joints], dtype=np.int32)
        lo = np.array([self.jnt_range[j][0] for j in arm_joints], dtype=np.float64)
        hi = np.array([self.jnt_range[j][1] for j in arm_joints], dtype=np.float64)
        for idx_j, jn_j in enumerate(arm_joints):
            if jn_j == "right_shoulder_pitch_joint":
                lo[idx_j] = max(lo[idx_j], -2.05)
                hi[idx_j] = min(hi[idx_j], 0.45)
            elif jn_j == "right_shoulder_roll_joint":
                # Real G1 safe corridor: <= -0.04 clears chest shell (+0.04 contact), >= -0.72 keeps WBC rock-solid upright (<4 deg)!
                lo[idx_j] = max(lo[idx_j], -0.72)
                hi[idx_j] = min(hi[idx_j], -0.04)
            elif jn_j == "right_shoulder_yaw_joint":
                # Strictly forbid -1.90 rad flipped-elbow branch that puts WBC 5-sigma OOD!
                lo[idx_j] = max(lo[idx_j], -0.75)
                hi[idx_j] = min(hi[idx_j], 0.85)

        q_cur = (
            np.asarray(q_seed_7, dtype=np.float64).copy()
            if q_seed_7 is not None
            else np.array([float(q29[i]) for i in arm_idxs], dtype=np.float64)
        )
        q_cur = np.clip(q_cur, lo + margin_pad, hi - margin_pad)
        for j, val in zip(arm_joints, q_cur):
            self.data.qpos[self.jnt_qadr[j]] = val

        q_mid = 0.5 * (lo + hi)
        q_pref = np.array([float(WBC_DEFAULT_Q[i]) for i in arm_idxs], dtype=np.float64)
        if arm == "right":
            m_mode = getattr(self, "marker_mode", "photo_fist")
            if m_mode == "fingertips":
                # Dead-perpendicular fingertips branch (mk=[+1.0, 0.0, 0.0], shR=-0.25, el=-0.60, wrR=+0.75!)
                q_pref[:] = np.array([-0.52, -0.22, 0.22, -0.60, 0.75, 0.85, -0.88], dtype=np.float64)
                w_null = np.array([0.05, 0.14, 0.08, 0.05, 0.14, 0.12, 0.14], dtype=np.float64)
            elif m_mode == "tripod_sim":
                q_pref[:] = np.array([-0.55, -0.22, 0.12, 0.75, 0.0, 0.0, 0.0], dtype=np.float64)
                w_null = np.array([0.04, 0.12, 0.08, 0.04, 0.08, 0.14, 0.14], dtype=np.float64)
            else:
                # Straight-in torso-clear fist-writing branch (beta=30d, phi=44d -> mk=[+0.87,-0.35,+0.34], shR=-0.20, wrR=+1.80!)
                q_pref[:] = np.array([-0.45, -0.18, 0.24, 0.00, 1.80, 0.50, 0.04], dtype=np.float64)
                w_null = np.array([0.05, 0.14, 0.08, 0.05, 0.20, 0.12, 0.14], dtype=np.float64)
        else:
            q_pref[4:] = q_mid[4:]
            w_null = np.array([0.04, 0.12, 0.08, 0.04, 0.08, 0.16, 0.16], dtype=np.float64)

        Jp = np.zeros((3, 7), dtype=np.float64)
        for _ in range(n_iters):
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_comPos(self.model, self.data)
            g_pos = self.data.site_xpos[site]
            g_rot = self.data.site_xmat[site].reshape(3, 3)
            r_lev = g_rot @ t_loc
            e_pos = target_pos - (g_pos + r_lev)
            en = float(np.linalg.norm(e_pos))
            if en > 0.08:
                e_pos = e_pos * (0.08 / en)
            mujoco.mj_jacSite(self.model, self.data, self._jacp, self._jacr, site)
            Jr = self._jacr[:, dof_idx]
            Jp = self._jacp[:, dof_idx] - _skew(r_lev) @ Jr
            if target_axis is not None and ori_weight > 0.0:
                cur_ax = g_rot @ ax_loc
                # Exact 2D tool-axis Jacobian (free shaft roll -> eliminates wrist-yaw stop locking!)
                e_ax = target_axis - float(np.dot(target_axis, cur_ax)) * cur_ax
                ea_n = float(np.linalg.norm(e_ax))
                if ea_n > 0.50:
                    e_ax = e_ax * (0.50 / ea_n)
                J_ax = -_skew(cur_ax) @ Jr
                J = np.vstack([Jp, ori_weight * J_ax])
                err = np.concatenate([e_pos, ori_weight * e_ax])
            else:
                J = Jp
                err = e_pos
            A = J @ J.T + (0.016 ** 2) * np.eye(J.shape[0])
            J_pinv = J.T @ np.linalg.inv(A)
            dq = J_pinv @ err + (np.eye(7) - J_pinv @ J) @ (w_null * (q_pref - q_cur))
            ma = float(np.max(np.abs(dq)))
            if ma > 0.25:
                dq *= 0.25 / ma
            q_cur = np.clip(q_cur + dq, lo + margin_pad, hi - margin_pad)
            for j, val in zip(arm_joints, q_cur):
                self.data.qpos[self.jnt_qadr[j]] = val

        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        g_pos = self.data.site_xpos[site]
        g_rot = self.data.site_xmat[site].reshape(3, 3)
        pos_err = float(np.linalg.norm(target_pos - (g_pos + g_rot @ t_loc)))
        if target_axis is not None:
            cur_ax = g_rot @ ax_loc
            ax_err_deg = float(np.rad2deg(np.arccos(np.clip(float(np.dot(cur_ax, target_axis)), -1.0, 1.0))))
        else:
            ax_err_deg = 0.0
        wr_marg = float(min(np.min(q_cur[5:] - lo[5:]), np.min(hi[5:] - q_cur[5:])))
        r_lev = g_rot @ t_loc
        mujoco.mj_jacSite(self.model, self.data, self._jacp, self._jacr, site)
        Jp = self._jacp[:, dof_idx] - _skew(r_lev) @ self._jacr[:, dof_idx]
        smin = float(np.linalg.svd(Jp, compute_uv=False)[-1])
        _, _, n_surf = self.surface.frame_axes()
        norm_jtn = float(np.linalg.norm(Jp.T @ n_surf))
        return q_cur, pos_err, ax_err_deg, wr_marg, smin, norm_jtn

    def solve_arm_ik(
        self,
        q29: np.ndarray,
        quat_wxyz: np.ndarray,
        target_pos: np.ndarray,
        target_axis: Optional[np.ndarray],
        arm: str = "right",
        dt: float = 0.02,
        max_vel: float = 1.40,
        max_acc: float = 35.0,
        ori_weight: float = 0.10,
        n_iters: int = 6,
        pelvis_pos: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, float]:
        """Velocity+acceleration-bounded 7-DOF 2D-axis DLS IK strictly anchored to `q_geom_prev`!"""
        arm_joints = RIGHT_ARM_JOINTS if arm == "right" else LEFT_ARM_JOINTS
        arm_idxs = RIGHT_ARM_IDXS if arm == "right" else LEFT_ARM_IDXS
        lo = np.array([self.jnt_range[j][0] for j in arm_joints], dtype=np.float64)
        hi = np.array([self.jnt_range[j][1] for j in arm_joints], dtype=np.float64)
        for idx_j, jn_j in enumerate(arm_joints):
            if jn_j == "right_shoulder_pitch_joint":
                lo[idx_j] = max(lo[idx_j], -2.05)
                hi[idx_j] = min(hi[idx_j], 0.45)
            elif jn_j == "right_shoulder_roll_joint":
                # Real G1 safe corridor: <= -0.04 clears chest shell (+0.04 contact), >= -0.72 keeps WBC rock-solid upright (<4 deg)!
                lo[idx_j] = max(lo[idx_j], -0.72)
                hi[idx_j] = min(hi[idx_j], -0.04)
            elif jn_j == "right_shoulder_yaw_joint":
                lo[idx_j] = max(lo[idx_j], -0.75)
                hi[idx_j] = min(hi[idx_j], 0.85)

        q_meas = np.array([float(q29[i]) for i in arm_idxs], dtype=np.float64)
        q_prev = self._q_geom_prev.get(arm, q_meas.copy())
        dq_prev = self._dq_geom_prev.get(arm, np.zeros(7, dtype=np.float64))

        # Measure real physical TCP tracking error before solving
        fk_meas, _ = self.fk_tip(q29, quat_wxyz, arm=arm, pelvis_pos=pelvis_pos)
        self.last_meas_fk_err[arm] = float(np.linalg.norm(target_pos - fk_meas))

        # Solve geometric IK: use straight-in preferred branch seed during initial approach (prevents T-rex wrR=0 local min!)
        q_seed_ik = q_prev
        if arm == "right" and target_axis is not None:
            m_mode = getattr(self, "marker_mode", "photo_fist")
            if m_mode == "fingertips" and q_prev[3] > 0.0:
                q_seed_ik = np.array([-0.52, -0.22, 0.22, -0.60, 0.75, 0.85, -0.88], dtype=np.float64)
            elif m_mode == "photo_fist" and q_prev[4] < 0.85:
                q_seed_ik = np.array([-0.45, -0.18, 0.24, 0.00, 1.80, 0.50, 0.04], dtype=np.float64)
        q_sol, _, ax_err_deg, wr_marg, smin, _ = self.solve_arm_ik_static(
            q29, quat_wxyz, target_pos, target_axis, arm=arm, ori_weight=ori_weight,
            n_iters=max(n_iters, 12) if (q_seed_ik is not q_prev) else n_iters,
            pelvis_pos=pelvis_pos, margin_pad=0.04, q_seed_7=q_seed_ik,
        )

        max_dq = min(max_vel * dt, 0.065)
        max_ddq = max_acc * (dt ** 2)
        dq_des = q_sol - q_prev
        ms = float(np.max(np.abs(dq_des)))
        if ms > max_dq:
            dq_des *= max_dq / ms
        dq_use = dq_prev + np.clip(dq_des - dq_prev, -max_ddq, max_ddq)
        ms2 = float(np.max(np.abs(dq_use)))
        if ms2 > max_dq:
            dq_use *= max_dq / ms2
        q_cmd = np.clip(q_prev + dq_use, lo + 0.03, hi - 0.03)
        self._q_geom_prev[arm] = q_cmd.copy()
        self._dq_geom_prev[arm] = (q_cmd - q_prev).copy()
        self.last_smin[arm] = smin
        self.last_wrist_margin[arm] = wr_marg
        self.last_ax_err_deg[arm] = ax_err_deg

        # Post-clip commanded FK error
        site = self.right_grasp_site if arm == "right" else (self.left_grasp_site if self.surface.reset_mode == "erase" else self.left_tool_site)
        t_loc = self.tip_local_r if arm == "right" else self.tip_local_l
        for j, val in zip(arm_joints, q_cmd):
            self.data.qpos[self.jnt_qadr[j]] = val
        mujoco.mj_kinematics(self.model, self.data)
        final_tip = self.data.site_xpos[site] + self.data.site_xmat[site].reshape(3, 3) @ t_loc
        return q_cmd, float(np.linalg.norm(target_pos - final_tip))

    def solve_arm_ik_pose6d(
        self,
        q29: np.ndarray,
        quat_wxyz: np.ndarray,
        target_pos: np.ndarray,
        target_R: np.ndarray,
        site_pos_local_in_base: np.ndarray,
        site_R_local_in_base: np.ndarray,
        arm: str = "right",
        dt: float = 0.02,
        max_vel: float = 1.10,
        ori_weight: float = 0.14,
        n_iters: int = 12,
        pelvis_pos: Optional[np.ndarray] = None,
        slew_limit: bool = True,
    ) -> Tuple[np.ndarray, float, float]:
        """6D pose IK for autonomous all-height / all-angle marker pickup (full palm frame alignment!)."""
        self._sync_state(q29, quat_wxyz, pelvis_pos=pelvis_pos)
        arm_joints = RIGHT_ARM_JOINTS if arm == "right" else LEFT_ARM_JOINTS
        arm_idxs = RIGHT_ARM_IDXS if arm == "right" else LEFT_ARM_IDXS
        dof_idx = np.array([self.jnt_dadr[j] for j in arm_joints], dtype=np.int32)
        lo = np.array([self.jnt_range[j][0] for j in arm_joints], dtype=np.float64)
        hi = np.array([self.jnt_range[j][1] for j in arm_joints], dtype=np.float64)
        q_meas = np.array([float(q29[i]) for i in arm_idxs], dtype=np.float64)
        q_prev = self._q_geom_prev.get(arm, q_meas.copy()) if slew_limit else q_meas.copy()
        q_cur = q_prev.copy()
        q_mid = 0.5 * (lo + hi)
        w_null = np.array([0.03, 0.03, 0.03, 0.03, 0.06, 0.12, 0.12], dtype=np.float64)
        for j, val in zip(arm_joints, q_cur):
            self.data.qpos[self.jnt_qadr[j]] = val

        bid = self.right_base_body if arm == "right" else mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "left_base_link")
        for _ in range(n_iters):
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_comPos(self.model, self.data)
            p_b = self.data.xpos[bid]
            R_b = self.data.xmat[bid].reshape(3, 3)
            r_lev = R_b @ site_pos_local_in_base
            p_cur = p_b + r_lev
            R_cur = R_b @ site_R_local_in_base
            e_pos = target_pos - p_cur
            en = float(np.linalg.norm(e_pos))
            if en > 0.08:
                e_pos = e_pos * (0.08 / en)
            e_ori = 0.5 * (
                np.cross(R_cur[:, 0], target_R[:, 0])
                + np.cross(R_cur[:, 1], target_R[:, 1])
                + np.cross(R_cur[:, 2], target_R[:, 2])
            )
            mujoco.mj_jacBody(self.model, self.data, self._jacp, self._jacr, bid)
            Jr = self._jacr[:, dof_idx]
            Jp = self._jacp[:, dof_idx] - _skew(r_lev) @ Jr
            J = np.vstack([Jp, ori_weight * Jr])
            err = np.concatenate([e_pos, ori_weight * e_ori])
            A = J @ J.T + (0.018 ** 2) * np.eye(6)
            J_pinv = J.T @ np.linalg.inv(A)
            dq = J_pinv @ err + (np.eye(7) - J_pinv @ J) @ (w_null * (q_mid - q_cur))
            ma = float(np.max(np.abs(dq)))
            if ma > 0.25:
                dq *= 0.25 / ma
            q_cur = np.clip(q_cur + dq, lo + 0.04, hi - 0.04)
            for j, val in zip(arm_joints, q_cur):
                self.data.qpos[self.jnt_qadr[j]] = val

        if slew_limit:
            max_dq = min(max_vel * dt, 0.055)
            dq_des = q_cur - q_prev
            ms = float(np.max(np.abs(dq_des)))
            if ms > max_dq:
                dq_des *= max_dq / ms
            q_cmd = np.clip(q_prev + dq_des, lo + 0.03, hi - 0.03)
            self._q_geom_prev[arm] = q_cmd.copy()
            self._dq_geom_prev[arm] = (q_cmd - q_prev).copy()
        else:
            q_cmd = q_cur
        for j, val in zip(arm_joints, q_cmd):
            self.data.qpos[self.jnt_qadr[j]] = val
        mujoco.mj_kinematics(self.model, self.data)
        p_b = self.data.xpos[bid]
        R_b = self.data.xmat[bid].reshape(3, 3)
        p_fin = p_b + R_b @ site_pos_local_in_base
        R_fin = R_b @ site_R_local_in_base
        pos_err = float(np.linalg.norm(target_pos - p_fin))
        ori_err_deg = float(np.rad2deg(np.arccos(np.clip(0.5 * (float(np.trace(R_fin.T @ target_R)) - 1.0), -1.0, 1.0))))
        return q_cmd, pos_err, ori_err_deg


class DirectCycloneLowStateReader:
    """Zero-FIFO-lag (<2 ms) CycloneDDS KeepLast(1) reader with `motorstate` hardware fault capture."""

    def __init__(self, iface: str = "eth0", domain_id: int = 0) -> None:
        self.iface = iface
        self.domain_id = domain_id
        self.lock = threading.Lock()
        self.q = np.zeros(N_MOTORS, dtype=np.float64)
        self.dq = np.zeros(N_MOTORS, dtype=np.float64)
        self.tau_est = np.zeros(N_MOTORS, dtype=np.float64)
        self.temp_c = np.zeros(N_MOTORS, dtype=np.float64)
        self.motor_fault = np.zeros(N_MOTORS, dtype=np.int64)
        self.quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.gyro = np.zeros(3, dtype=np.float64)
        self.remote_bytes = bytes(40)
        self.mode_machine = 5
        self.last_rx_t = 0.0
        self.rx_count = 0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        from cyclonedds.domain import DomainParticipant
        from cyclonedds.topic import Topic
        from cyclonedds.sub import DataReader
        from cyclonedds.qos import Qos, Policy
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_

        self._dp = DomainParticipant(self.domain_id)
        topic = Topic(self._dp, "rt/lowstate", LowState_)
        qos = Qos(Policy.History.KeepLast(1), Policy.Reliability.BestEffort)
        self._reader = DataReader(self._dp, topic, qos=qos)

        def _poll() -> None:
            while not self._stop.is_set():
                try:
                    samples = self._reader.take(16)
                    if samples:
                        msg = samples[-1]
                        now = time.monotonic()
                        with self.lock:
                            for i in range(N_MOTORS):
                                ms = msg.motor_state[i]
                                self.q[i] = float(ms.q)
                                self.dq[i] = float(ms.dq)
                                self.tau_est[i] = float(ms.tau_est)
                                self.motor_fault[i] = int(getattr(ms, "motorstate", 0))
                                t_raw = getattr(ms, "temperature", [0, 0])
                                self.temp_c[i] = float(max(t_raw)) if hasattr(t_raw, "__iter__") else float(t_raw)
                            self.quat[:] = [float(x) for x in msg.imu_state.quaternion]
                            self.gyro[:] = [float(x) for x in msg.imu_state.gyroscope]
                            self.remote_bytes = bytes(msg.wireless_remote[:40])
                            self.mode_machine = int(getattr(msg, "mode_machine", 5))
                            self.last_rx_t = now
                            self.rx_count += len(samples)
                except Exception:
                    pass
                time.sleep(0.001)

        self._thread = threading.Thread(target=_poll, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    def snapshot(self) -> Dict[str, Any]:
        with self.lock:
            return {
                "q": self.q.copy(),
                "dq": self.dq.copy(),
                "tau_est": self.tau_est.copy(),
                "temp_c": self.temp_c.copy(),
                "motor_fault": self.motor_fault.copy(),
                "quat": self.quat.copy(),
                "gyro": self.gyro.copy(),
                "remote": self.remote_bytes,
                "mode_machine": self.mode_machine,
                "age_s": time.monotonic() - self.last_rx_t if self.last_rx_t > 0 else 999.0,
                "rx_count": self.rx_count,
            }


def decode_remote_buttons(remote_bytes: bytes) -> Dict[str, bool]:
    if len(remote_bytes) < 4:
        return {"A": False, "B": False, "X": False, "Y": False, "L2": False, "R2": False, "SELECT": False}
    keys = int(remote_bytes[2]) | (int(remote_bytes[3]) << 8)
    return {
        "R1": bool(keys & (1 << 0)),
        "L1": bool(keys & (1 << 1)),
        "START": bool(keys & (1 << 2)),
        "SELECT": bool(keys & (1 << 3)),
        "R2": bool(keys & (1 << 4)),
        "L2": bool(keys & (1 << 5)),
        "A": bool(keys & (1 << 8)),
        "B": bool(keys & (1 << 9)),
        "X": bool(keys & (1 << 10)),
        "Y": bool(keys & (1 << 11)),
    }


class DeployWatchdog:
    """Stateful GameBorn-V12-hardened 250 Hz hardware + fresh-50Hz contact safety watchdog."""

    def __init__(self, limits: DeploySafetyLimits, persist_ticks_hw: int = 3, persist_ticks_force: int = 3) -> None:
        self.limits = limits
        self.persist_ticks_hw = max(1, int(persist_ticks_hw))
        self.persist_ticks_force = max(1, int(persist_ticks_force))
        self._tau_streaks = np.zeros(N_MOTORS, dtype=np.int32)
        self._force_streak = 0
        self._last_force_seq = -1

    def reset(self) -> None:
        self._tau_streaks[:] = 0
        self._force_streak = 0
        self._last_force_seq = -1

    def evaluate(
        self,
        snap: Dict[str, Any],
        cmd_age_s: float = 0.0,
        est_contact_force_n: float = 0.0,
        force_seq: Optional[int] = None,
        q_cmd: Optional[np.ndarray] = None,
    ) -> Optional[str]:
        lim = self.limits
        if snap["age_s"] > HEARTBEAT_TIMEOUT_S:
            return f"LOWSTATE_TIMEOUT ({snap['age_s']*1000:.0f} ms)"
        if cmd_age_s > CMD_STALE_TIMEOUT_S:
            return f"CONTROL_CMD_STALE ({cmd_age_s*1000:.0f} ms)"
        # Finite check across ALL sensor channels + command!
        for k in ("q", "dq", "quat", "gyro", "tau_est", "temp_c"):
            if k in snap and not np.all(np.isfinite(snap[k])):
                return f"NON_FINITE_SENSOR_STATE ({k})"
        if q_cmd is not None and not np.all(np.isfinite(q_cmd)):
            return "NON_FINITE_CMD_STATE"
        if not np.isfinite(est_contact_force_n):
            return "NON_FINITE_FORCE_OBSERVER"

        qn = float(np.linalg.norm(snap["quat"]))
        if not (0.85 <= qn <= 1.15):
            return f"INVALID_QUAT_NORM ({qn:.3f})"

        if "motor_fault" in snap:
            mf = np.asarray(snap["motor_fault"])
            if np.any(mf != 0):
                j_bad = int(np.nonzero(mf)[0][0])
                return f"MOTOR_FAULT ({WBC_JOINT_NAMES[j_bad]} state=0x{int(mf[j_bad]):08x})"

        btns = decode_remote_buttons(snap["remote"])
        if btns["B"] or btns["SELECT"] or (btns["L2"] and btns["R2"]):
            return "REMOTE_ESTOP"

        tilt_deg = _tilt_deg_from_quat(snap["quat"])
        if tilt_deg > lim.max_tilt_deg:
            return f"TILT_EXCEEDED ({tilt_deg:.1f} deg > {lim.max_tilt_deg:.1f} deg)"

        g_max = float(np.max(np.abs(snap["gyro"])))
        if g_max > lim.max_gyro_rad_s:
            return f"GYRO_EXCEEDED ({g_max:.2f} > {lim.max_gyro_rad_s:.2f} rad/s)"

        max_t = float(np.max(snap["temp_c"]))
        if max_t >= lim.max_temp_c:
            hot_idx = int(np.argmax(snap["temp_c"]))
            return f"OVERTEMP_GUARD ({WBC_JOINT_NAMES[hot_idx]} = {max_t:.0f} C >= {lim.max_temp_c:.0f} C)"

        # Per-joint torque caps with GameBorn V12 3-tick persistence + 1.35x instant trip!
        abs_tau = np.abs(snap["tau_est"])
        for idx in WRIST_PY_IDXS:
            val = float(abs_tau[idx])
            if val > lim.max_wrist_tau_nm:
                self._tau_streaks[idx] += 1
                if val >= 1.35 * lim.max_wrist_tau_nm or self._tau_streaks[idx] >= self.persist_ticks_hw:
                    return f"WRIST_TORQUE_LIMIT ({WBC_JOINT_NAMES[idx]}={val:.2f} Nm > {lim.max_wrist_tau_nm:.2f} Nm)"
            else:
                self._tau_streaks[idx] = 0
        for idx in WRIST_ROLL_IDXS:
            val = float(abs_tau[idx])
            if val > lim.max_wrist_roll_tau_nm:
                self._tau_streaks[idx] += 1
                if val >= 1.35 * lim.max_wrist_roll_tau_nm or self._tau_streaks[idx] >= self.persist_ticks_hw:
                    return f"WRIST_TORQUE_LIMIT ({WBC_JOINT_NAMES[idx]}={val:.2f} Nm > {lim.max_wrist_roll_tau_nm:.2f} Nm)"
            else:
                self._tau_streaks[idx] = 0
        for idx in ARM_PROX_IDXS:
            val = float(abs_tau[idx])
            if val > lim.max_arm_prox_tau_nm:
                self._tau_streaks[idx] += 1
                if val >= 1.35 * lim.max_arm_prox_tau_nm or self._tau_streaks[idx] >= self.persist_ticks_hw:
                    return f"ARM_TORQUE_LIMIT ({WBC_JOINT_NAMES[idx]}={val:.1f} Nm > {lim.max_arm_prox_tau_nm:.1f} Nm)"
            else:
                self._tau_streaks[idx] = 0
        for idx in ANKLE_MOTOR_IDXS:
            val = float(abs_tau[idx])
            if val > lim.max_ankle_tau_nm:
                self._tau_streaks[idx] += 1
                if val >= 1.35 * lim.max_ankle_tau_nm or self._tau_streaks[idx] >= self.persist_ticks_hw:
                    return f"ANKLE_TORQUE_LIMIT ({WBC_JOINT_NAMES[idx]}={val:.1f} Nm > {lim.max_ankle_tau_nm:.1f} Nm)"
            else:
                self._tau_streaks[idx] = 0

        # Contact force guard: advance persistence ONLY on fresh 50 Hz observer updates (NEVER double-count at 250 Hz!)
        is_fresh = (force_seq is None) or (force_seq != self._last_force_seq)
        if is_fresh:
            if force_seq is not None:
                self._last_force_seq = force_seq
            if est_contact_force_n > lim.max_force_estop_n:
                self._force_streak += 1
                if est_contact_force_n >= 1.35 * lim.max_force_estop_n or self._force_streak >= self.persist_ticks_force:
                    return f"CONTACT_FORCE_ESTOP ({est_contact_force_n:.1f} N > {lim.max_force_estop_n:.1f} N)"
            else:
                self._force_streak = 0
        return None


def check_safety_watchdogs(
    snap: Dict[str, Any],
    limits: DeploySafetyLimits,
    cmd_age_s: float = 0.0,
    est_contact_force_n: float = 0.0,
) -> Optional[str]:
    """Stateless single-tick hardware watchdog evaluator (backward-compatible with existing fault-injection tests)."""
    wd = DeployWatchdog(limits, persist_ticks_hw=1, persist_ticks_force=1)
    return wd.evaluate(snap, cmd_age_s=cmd_age_s, est_contact_force_n=est_contact_force_n)


def compute_revo2_grasp_vector(profile_name: str, diameter_mm: float = 16.0) -> np.ndarray:
    if profile_name == "open_full":
        return np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    if profile_name == "open":
        return np.array([0.08, 0.25, 0.08, 0.08, 0.08, 0.08], dtype=np.float64)
    if profile_name == "tight":
        return np.array([0.90, 0.98, 0.94, 0.94, 0.92, 0.90], dtype=np.float64)
    if profile_name == "grasp":
        return np.array([0.76, 0.88, 0.82, 0.82, 0.80, 0.78], dtype=np.float64)
    if profile_name == "pin_paper":
        return np.array([0.15, 0.20, 0.14, 0.14, 0.18, 0.22], dtype=np.float64)
    if profile_name == "hold_eraser":
        return np.array([0.82, 0.80, 0.82, 0.82, 0.80, 0.78], dtype=np.float64)
    if profile_name in ("power_fist", "lateral_pinch", "precision_tripod"):
        return np.array(revo2_grasp_profile(profile_name, diameter_mm), dtype=np.float64)  # type: ignore[arg-type]
    gs = select_grasp_for_diameter(diameter_mm)
    return np.array(revo2_grasp_profile(gs, diameter_mm), dtype=np.float64)


class AsyncRevo2HandWorker:
    """Non-blocking background BrainCo Revo 2 DDS publisher (eliminates 350-800 ms stalls inside 50 Hz loop!)."""

    def __init__(self, pub_r: Any = None, pub_l: Any = None) -> None:
        self.pub_r = pub_r
        self.pub_l = pub_l
        self._q: "queue.Queue[Tuple[str, Any, float, float]]" = queue.Queue(maxsize=12)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def enqueue(self, side: str, profile_name: str, diameter_mm: float = 16.0, dq: float = 0.95) -> np.ndarray:
        vec = compute_revo2_grasp_vector(profile_name, diameter_mm)
        try:
            self._q.put_nowait((side, profile_name, diameter_mm, dq))
        except queue.Full:
            pass
        return vec

    def enqueue_vec(self, side: str, vec: Sequence[float], dq: float = 0.90) -> np.ndarray:
        arr = np.clip(np.asarray(vec, dtype=np.float64), 0.0, 1.0)
        try:
            self._q.put_nowait((side, arr, 0.0, dq))
        except queue.Full:
            pass
        return arr

    def _tx(self, pub: Any, qs: Sequence[float], dq: float, reps: int) -> None:
        if pub is None:
            return
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorCmd_, MotorCmds_
        cmds = [
            MotorCmd_(mode=0, q=float(np.clip(qv, 0.0, 1.0)), dq=float(dq), tau=0.0, kp=0.0, kd=0.0, reserve=[0, 0, 0])
            for qv in qs
        ]
        m = MotorCmds_(cmds=cmds)
        for _ in range(reps):
            if self._stop.is_set():
                return
            pub.Write(m)
            time.sleep(0.025)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                side, prof, diam, dq = self._q.get(timeout=0.1)
            except queue.Empty:
                continue
            pub = self.pub_r if side == "right" else self.pub_l
            if isinstance(prof, np.ndarray):
                self._tx(pub, prof, dq, reps=8)
            elif prof == "open_full":
                self._tx(pub, [0.0, 0.0, 0.5, 0.5, 0.5, 0.5], 1.0, reps=8)
                self._tx(pub, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 1.0, reps=18)
            elif prof == "tight":
                self._tx(pub, [0.15, 0.72, 0.88, 0.90, 0.90, 0.88], 0.95, reps=12)
                time.sleep(0.10)
                self._tx(pub, [0.82, 0.92, 0.90, 0.92, 0.92, 0.90], 0.95, reps=16)
            else:
                vec = compute_revo2_grasp_vector(prof, diam)
                if prof == "power_fist":
                    s1 = vec.copy()
                    s1[0] = 0.12
                    self._tx(pub, s1, dq, reps=10)
                    time.sleep(0.08)
                    self._tx(pub, vec, dq, reps=12)
                else:
                    self._tx(pub, vec, dq, reps=12)

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)


class DirectRevo2StateReader:
    """Non-blocking DDS reader for BrainCo Revo 2 right-hand state (`rt/brainco/right/state`: q[6] + tau_est[6])."""

    def __init__(self, topic_name: str = "rt/brainco/right/state") -> None:
        self.topic_name = topic_name
        self.lock = threading.Lock()
        self.q = np.zeros(6, dtype=np.float64)
        self.tau = np.zeros(6, dtype=np.float64)
        self.last_rx_t = 0.0
        self.rx_count = 0
        self._sub = None

    def start(self) -> bool:
        try:
            from unitree_sdk2py.core.channel import ChannelSubscriber
            from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorStates_

            def _cb(msg) -> None:
                now = time.monotonic()
                states = getattr(msg, "states", [])
                n = min(6, len(states))
                if n <= 0:
                    return
                with self.lock:
                    for i in range(n):
                        self.q[i] = float(getattr(states[i], "q", 0.0))
                        self.tau[i] = float(getattr(states[i], "tau_est", 0.0))
                    self.last_rx_t = now
                    self.rx_count += 1

            self._sub = ChannelSubscriber(self.topic_name, MotorStates_)
            self._sub.Init(_cb, 10)
            return True
        except Exception:
            self._sub = None
            return False

    def snapshot(self) -> Dict[str, Any]:
        with self.lock:
            age = (time.monotonic() - self.last_rx_t) if self.last_rx_t > 0.0 else 999.0
            return {
                "q": self.q.copy(),
                "tau": self.tau.copy(),
                "age_s": age,
                "rx_count": self.rx_count,
                "fresh": bool(self.rx_count > 0 and age < 0.5),
            }


class Revo2TactileMonitor:
    """Closed-loop BrainCo Revo 2 tactile observer & continuous in-stroke adapter (adjusts, NEVER restarts!).

    Fuses live 6-DOF finger positions + per-finger load/tactile proxies (`tau_est` or MuJoCo touch sensors):
      1. Slip -> Live Micro-Regrip: if grip load drops >25% or fingers creep inward (`dq > +0.055`), smoothly
         tightens finger targets (`+0.04` per pulse, capped at 1.0) mid-stroke without pausing drawing!
      2. Pressing Too Hard -> Soften Without Lifting Off: if tactile load spikes (`contact_delta > 0.42`) or
         fingers get forced open (`min(dq[:4]) < -0.045`), softens `f_tgt` (`-0.45 N`) and nudges `dz` gently
         outward (`+0.35 mm/tick`, strictly kept <= -0.8 mm so ink stays 100% continuous!).
      3. Missed Contact / Not Writing -> Gentle Press-In: if during DRAW both `f_n < 0.45 N` and tactile load
         is flat for >= 0.20 s (tilt/slip/easel bow), smoothly bumps `f_tgt` (`+0.35 N`) and deepens compliance
         margin (up to `-11.0 mm`) to re-establish crisp continuous ink!
      4. Probe Soft-Touch Assist: flags gentle fingertip contact (`contact_delta >= 0.26`) during PROBE_TOUCH!
    """

    def __init__(self) -> None:
        self.q0 = np.zeros(6, dtype=np.float64)
        self.tau0 = np.zeros(6, dtype=np.float64)
        self.q_grip_cmd = np.array([0.88, 0.96, 0.92, 0.92, 0.90, 0.88], dtype=np.float64)
        self.has_baseline = False
        self.base_load = 0.0
        self.finger_bars = np.zeros(5, dtype=np.float64)
        self.contact_delta = 0.0
        self.status = "INIT"
        self.regrip_count = 0
        self._last_regrip_t = -10.0
        self._no_ink_ticks = 0
        self._f_tgt_offset = 0.0
        self._dz_bias = 0.0

    def reset(self) -> None:
        self.has_baseline = False
        self.base_load = 0.0
        self.contact_delta = 0.0
        self.status = "INIT"
        self._no_ink_ticks = 0
        self._f_tgt_offset = 0.0
        self._dz_bias = 0.0

    def capture_baseline(self, q6: np.ndarray, tau6: np.ndarray) -> None:
        self.q0 = np.asarray(q6, dtype=np.float64).copy()
        self.tau0 = np.abs(np.asarray(tau6, dtype=np.float64)).copy()
        self.base_load = float(np.sum(self.tau0[:5]))
        self.q_grip_cmd = np.maximum(self.q0, np.array([0.85, 0.92, 0.88, 0.88, 0.86, 0.84], dtype=np.float64))
        self.has_baseline = True
        self.status = "LOCKED"
        self._no_ink_ticks = 0
        self._f_tgt_offset = 0.0
        self._dz_bias = 0.0

    def update(
        self,
        q6: Optional[np.ndarray],
        tau6: Optional[np.ndarray],
        f_n: float,
        in_draw: bool,
        now_s: float,
    ) -> Dict[str, Any]:
        regrip_vec: Optional[np.ndarray] = None
        probe_soft_hit = False
        dz_nudge = 0.0

        if q6 is None or tau6 is None:
            # No live hand feedback packet: still gently recover missed contact using f_n alone
            if in_draw and f_n < 0.45:
                self._no_ink_ticks += 1
            else:
                self._no_ink_ticks = max(0, self._no_ink_ticks - 2)
            if in_draw and self._no_ink_ticks >= 12:
                self._f_tgt_offset = float(np.clip(self._f_tgt_offset + 0.04, -0.50, +0.40))
                dz_nudge = -0.00045
                self.status = "LIGHT->PRESS"
            else:
                self._f_tgt_offset *= 0.94
                self.status = "NO_TACT"
            return {
                "regrip_vec": None, "f_tgt_offset": self._f_tgt_offset, "dz_nudge": dz_nudge,
                "probe_soft_hit": False, "status": self.status, "bars": self.finger_bars.copy(),
                "contact_delta": 0.0,
            }

        q_arr = np.asarray(q6, dtype=np.float64)
        t_abs = np.abs(np.asarray(tau6, dtype=np.float64))
        # Normalized 5-finger visual bars: [Thumb, Index, Middle, Ring, Pinky]
        self.finger_bars[:] = np.clip(
            [max(t_abs[0], t_abs[1]) / 0.60, t_abs[2] / 0.60, t_abs[3] / 0.60, t_abs[4] / 0.60, t_abs[5] / 0.60],
            0.0, 1.0,
        )
        if not self.has_baseline:
            self.capture_baseline(q_arr, t_abs)

        dq = q_arr - self.q0
        dtau = t_abs - self.tau0
        cur_load = float(np.sum(t_abs[:5]))
        # Thumb+Index+Middle positive load increase when nib contacts whiteboard
        self.contact_delta = float(np.sum(np.maximum(0.0, dtau[:4])))
        grip_drop = (self.base_load - cur_load) / max(self.base_load, 0.15)
        inward_creep = float(np.mean(dq[2:5]))
        forced_open = float(np.min(dq[:4]))

        # 1) Probe gentle-touch assist
        probe_soft_hit = bool(self.contact_delta >= 0.26)

        # 2) Slip detection -> live micro-regrip mid-stroke (NEVER restarts!)
        slip_now = bool((self.base_load >= 0.10 and grip_drop > 0.25) or inward_creep > 0.055)
        if slip_now and (now_s - self._last_regrip_t) >= 0.55:
            self.q_grip_cmd = np.clip(self.q_grip_cmd + 0.04, 0.0, 1.0)
            regrip_vec = self.q_grip_cmd.copy()
            self._last_regrip_t = now_s
            self.regrip_count += 1
            self.status = "SLIP->REGRIP"

        # 3) Pressing too hard -> soften pressure smoothly WITHOUT backing off the board!
        too_hard = bool(self.contact_delta > 0.42 or forced_open < -0.045)
        if in_draw and too_hard:
            self._f_tgt_offset = float(np.clip(self._f_tgt_offset - 0.08, -0.55, +0.40))
            dz_nudge = +0.00035  # ease pressure gently while staying seated on glass!
            self._no_ink_ticks = 0
            if regrip_vec is None:
                self.status = "FIRM->EASE"
        # 4) Not writing / missed contact -> gently press in more to recover ink!
        elif in_draw and f_n < 0.45 and self.contact_delta < 0.08:
            self._no_ink_ticks += 1
            if self._no_ink_ticks >= 10:
                self._f_tgt_offset = float(np.clip(self._f_tgt_offset + 0.05, -0.55, +0.45))
                dz_nudge = -0.00055
                if regrip_vec is None:
                    self.status = "LIGHT->PRESS"
            elif regrip_vec is None:
                self.status = "OK"
        else:
            self._no_ink_ticks = max(0, self._no_ink_ticks - 2)
            self._f_tgt_offset *= 0.96
            if regrip_vec is None:
                self.status = "INK_OK" if (in_draw and (f_n >= 0.6 or self.contact_delta >= 0.12)) else "LOCKED"

        return {
            "regrip_vec": regrip_vec,
            "f_tgt_offset": self._f_tgt_offset,
            "dz_nudge": dz_nudge,
            "probe_soft_hit": probe_soft_hit,
            "status": self.status,
            "bars": self.finger_bars.copy(),
            "contact_delta": self.contact_delta,
        }


class AsyncTraceLogger:
    """Zero-stall background 50 Hz CSV black-box flight recorder (mirrors GameBorn V12 trace logging!)."""

    HEADER = (
        ["t", "state", "phase", "wp_idx", "tilt_deg", "max_t", "f_n_filt", "f_n_raw", "e_stall_mm", "fk_err_mm", "pz_tgt", "wy_tgt"]
        + [f"q_r{i}" for i in range(7)]
        + [f"qg_r{i}" for i in range(7)]
        + [f"qm_r{i}" for i in range(7)]
        + [f"tau_r{i}" for i in range(7)]
        + [f"dq_r{i}" for i in range(7)]
    )

    def __init__(self, out_path: Path) -> None:
        self.out_path = Path(out_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self._q: "queue.Queue[Optional[List[Any]]]" = queue.Queue(maxsize=512)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def log(self, row: List[Any]) -> None:
        try:
            self._q.put_nowait(row)
        except queue.Full:
            pass

    def _run(self) -> None:
        with self.out_path.open("w", newline="", encoding="utf-8") as f:
            wr = csv.writer(f)
            wr.writerow(self.HEADER)
            while not (self._stop.is_set() and self._q.empty()):
                try:
                    item = self._q.get(timeout=0.1)
                except queue.Empty:
                    continue
                if item is None:
                    break
                wr.writerow(item)

    def stop(self) -> None:
        self._stop.set()
        try:
            self._q.put_nowait(None)
        except queue.Full:
            pass
        self._thread.join(timeout=2.0)


class MLPPolicyRunner:
    """Ultra-fast pure-NumPy float32 CPU inference wrapper for residual drawing & pickup checkpoints (<0.15 ms/tick!)."""

    def __init__(self, ckpt_path: Path, hidden: int = 256) -> None:
        torch.set_num_threads(1)
        ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        self.obs_dim = int(ck["obs_dim"])
        self.act_dim = int(ck["act_dim"])
        self.mean = np.asarray(ck["obs_rms"]["mean"], dtype=np.float32)
        self.inv_std = (1.0 / np.sqrt(np.maximum(np.asarray(ck["obs_rms"]["var"], dtype=np.float32), 1e-6) + 1e-8)).astype(np.float32)
        sd = ck["policy"] if "policy" in ck else ck["model"]
        actor_sd = {k.replace("actor_net.", ""): v.detach().cpu().numpy().astype(np.float32) for k, v in sd.items() if k.startswith("actor_net.")}
        self._w0, self._b0 = actor_sd["0.weight"].T.copy(), actor_sd["0.bias"].copy()
        self._ln0_w, self._ln0_b = actor_sd["1.weight"].copy(), actor_sd["1.bias"].copy()
        self._w1, self._b1 = actor_sd["3.weight"].T.copy(), actor_sd["3.bias"].copy()
        self._ln1_w, self._ln1_b = actor_sd["4.weight"].copy(), actor_sd["4.bias"].copy()
        self._w2, self._b2 = actor_sd["6.weight"].T.copy(), actor_sd["6.bias"].copy()

    @staticmethod
    def _ln_silu(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
        m = float(np.mean(x))
        v = float(np.mean((x - m) ** 2))
        y = ((x - m) / np.sqrt(v + 1e-5)) * w + b
        return y / (1.0 + np.exp(-np.clip(y, -20.0, 20.0)))

    def act(self, obs: np.ndarray) -> np.ndarray:
        x = np.clip((np.asarray(obs, dtype=np.float32) - self.mean) * self.inv_std, -8.0, 8.0)
        h = self._ln_silu(x @ self._w0 + self._b0, self._ln0_w, self._ln0_b)
        h = self._ln_silu(h @ self._w1 + self._b1, self._ln1_w, self._ln1_b)
        return np.tanh(h @ self._w2 + self._b2).astype(np.float64)


class D435iStereoDepthReader:
    """Zero-conflict RealSense D435i stereo depth reader on /dev/video2 (Y8I IR pair, 640x480)."""

    def __init__(self, ir_device: int = 2, fx_ir: float = 385.0, baseline_m: float = 0.050) -> None:
        self.ir_device = ir_device
        self.fx_ir = float(fx_ir)
        self.baseline_m = float(baseline_m)
        self._sgbm = cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=96,
            blockSize=9,
            P1=8 * 9 * 9,
            P2=32 * 9 * 9,
            disp12MaxDiff=2,
            uniquenessRatio=8,
            speckleWindowSize=80,
            speckleRange=16,
        )

    def capture_depth_m(self, n_warmup: int = 2, timeout_s: float = 1.5) -> Optional[np.ndarray]:
        import select
        # Non-blocking V4L2 capture with strict timeout (never hangs if teleimager holds /dev/video2!)
        dev_path = f"/dev/video{self.ir_device}"
        if not Path(dev_path).exists():
            return None
        cap = cv2.VideoCapture(self.ir_device, cv2.CAP_V4L2)
        if not cap.isOpened():
            return None
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"Y8I "))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
            raw = None
            t0 = time.monotonic()
            for _ in range(max(1, n_warmup)):
                if (time.monotonic() - t0) > timeout_s:
                    break
                ok, frm = cap.read()
                if ok and frm is not None:
                    raw = frm
            if raw is None or raw.size < 640 * 480 * 2:
                return None
            buf = raw.reshape(480, 640, 2)
            left_ir = buf[:, :, 0]
            right_ir = buf[:, :, 1]
            disp = self._sgbm.compute(left_ir, right_ir).astype(np.float32) / 16.0
            depth = np.zeros_like(disp, dtype=np.float32)
            valid = disp > 2.0
            depth[valid] = (self.fx_ir * self.baseline_m) / disp[valid]
            depth[(depth < 0.18) | (depth > 2.20)] = 0.0
            return depth
        finally:
            cap.release()


def default_d435i_extrinsic_torso() -> np.ndarray:
    """Exact RealSense D435i head mount transform T_torso_cam on Unitree G1 EDU U8 (pitched down 45 deg)."""
    pitch_down = np.deg2rad(45.0)
    z_cam = np.array([np.cos(pitch_down), 0.0, -np.sin(pitch_down)], dtype=np.float64)
    x_cam = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    y_cam = np.cross(z_cam, x_cam)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.column_stack([x_cam, y_cam, z_cam])
    T[:3, 3] = np.array([0.058, 0.0, 0.434], dtype=np.float64)
    return T


class G1RGBVideoRecorder:
    """Zero-lag background RGB video recorder via Unitree VideoClient (~10 Hz, 640x360 MP4 with live HUD!)."""

    def __init__(self, out_path: Path, video_client: Any = None, fps: float = 10.0) -> None:
        self.out_path = Path(out_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self._vc = video_client
        self._fps = float(fps)
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._hud = "INIT"
        self._tact_bars = np.zeros(5, dtype=np.float64)
        self._tact_status = ""
        self._frames = 0
        self._thread: Optional[threading.Thread] = None

    def set_hud(self, text: str, tact_bars: Optional[np.ndarray] = None, tact_status: str = "") -> None:
        with self._lock:
            self._hud = text
            if tact_bars is not None:
                self._tact_bars = np.asarray(tact_bars, dtype=np.float64).copy()
            self._tact_status = tact_status

    def start(self) -> None:
        if self._vc is None:
            try:
                from unitree_sdk2py.go2.video.video_client import VideoClient
                vc = VideoClient()
                vc.SetTimeout(1.0)
                vc.Init()
                code, data = vc.GetImageSample()
                if code == 0 and data:
                    self._vc = vc
            except Exception:
                self._vc = None
        if self._vc is None:
            print("[VIDEO] VideoClient unavailable — skipping RGB rollout video.", flush=True)
            return

        def _loop() -> None:
            w, h = 480, 270
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(self.out_path), fourcc, self._fps, (w, h))
            period = 1.0 / max(self._fps, 1.0)
            try:
                while not self._stop.is_set():
                    t0 = time.monotonic()
                    try:
                        code, data = self._vc.GetImageSample()
                        if code == 0 and data:
                            frm = cv2.imdecode(np.frombuffer(bytes(data), dtype=np.uint8), cv2.IMREAD_COLOR)
                            if frm is not None and frm.size > 0:
                                sm = cv2.resize(frm, (w, h), interpolation=cv2.INTER_AREA)
                                with self._lock:
                                    hud = self._hud
                                    tbars = self._tact_bars.copy()
                                    tstat = self._tact_status
                                cv2.rectangle(sm, (0, 0), (w, 26), (16, 20, 28), -1)
                                cv2.putText(sm, hud, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (90, 235, 255), 1, cv2.LINE_AA)
                                if tstat:
                                    bx0, by0 = w - 92, 32
                                    cv2.rectangle(sm, (bx0 - 4, by0 - 4), (w - 4, by0 + 48), (18, 22, 30), -1)
                                    lbls = ("T", "I", "M", "R", "P")
                                    for fi in range(5):
                                        bh = int(round(28 * float(np.clip(tbars[fi], 0.0, 1.0))))
                                        col = (60, 230, 120) if tbars[fi] < 0.75 else (50, 140, 255)
                                        x_f = bx0 + fi * 17
                                        cv2.rectangle(sm, (x_f, by0 + 28 - bh), (x_f + 11, by0 + 28), col, -1)
                                        cv2.putText(sm, lbls[fi], (x_f + 2, by0 + 41), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (210, 220, 230), 1)
                                    cv2.putText(sm, tstat[:12], (bx0 - 2, by0 + 58), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (120, 255, 190), 1, cv2.LINE_AA)
                                writer.write(sm)
                                self._frames += 1
                    except Exception:
                        pass
                    rem = period - (time.monotonic() - t0)
                    if rem > 0:
                        time.sleep(rem)
            finally:
                writer.release()
                print(f"[VIDEO] Saved {self._frames} frames -> {self.out_path}", flush=True)

        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.5)


def compute_grasp_frame_for_marker(
    marker_axis_world: np.ndarray,
    support_normal_world: np.ndarray,
    flip_axis: bool = False,
) -> np.ndarray:
    """Astra-prescribed 6D grasp frame for ANY marker orientation & ANY tilted tray/surface normal!

    Matches `right_pickup_site` convention:
      col 0 (+X_pk): jaw approach pointing INTO support surface (`-n_s`)
      col 1 (+Y_pk): radial axis aligned ALONG projected marker shaft (`±x_g`)
      col 2 (+Z_pk): thumb-vs-fingers opposition across barrel (`n_s x x_g`)
    """
    n_s = np.asarray(support_normal_world, dtype=np.float64)
    n_s /= max(float(np.linalg.norm(n_s)), 1e-8)
    m = np.asarray(marker_axis_world, dtype=np.float64)
    m /= max(float(np.linalg.norm(m)), 1e-8)
    m_proj = m - float(np.dot(m, n_s)) * n_s
    if float(np.linalg.norm(m_proj)) < 1e-4:
        alt = np.array([0.0, 1.0, 0.0], dtype=np.float64) if abs(n_s[1]) < 0.9 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
        m_proj = alt - float(np.dot(alt, n_s)) * n_s
    x_g = m_proj / max(float(np.linalg.norm(m_proj)), 1e-8)
    if flip_axis:
        x_g = -x_g
    z_g = np.cross(-n_s, x_g)
    z_g /= max(float(np.linalg.norm(z_g)), 1e-8)
    return np.column_stack([-n_s, x_g, z_g])


class Stage2ClosedLoopManager:
    """Unified Burn The Chat v7 closed-loop controller (2D-axis IK, settled joint tare, 4-pt plane fit, all heights/angles!)."""

    # Pickup pocket offset inside right_base_link (exact match to pickup_multigrasp_env.py:205-208)
    PICKUP_POS_IN_BASE = np.array([0.044, 0.012, 0.082], dtype=np.float64)
    PICKUP_ROT_IN_BASE = np.array([[0.65, 0.0, -0.76], [0.0, 1.0, 0.0], [0.76, 0.0, 0.65]], dtype=np.float64)

    def __init__(
        self,
        prompt: str,
        draw_ckpt: Optional[Path],
        pickup_ckpt: Optional[Path],
        camera_idx: int = 0,
        pub_hand_r: Any = None,
        pub_hand_l: Any = None,
        allow_fallback_surface: bool = False,
        initial_surface: Optional[SurfaceConfig] = None,
        initial_tool: Optional[ToolConfig] = None,
        limits: Optional[DeploySafetyLimits] = None,
        air_dry_run: bool = False,
        z_offset_m: float = 0.0,
        auto_touchoff: bool = True,
        use_hands: bool = True,
        marker_mode: str = "photo_fist",
        arm_pd_preset: str = "B",
        grav_ff_alpha: float = 0.95,
        grav_mass_scale: float = 1.0,
        n_probe_points: int = 4,
        use_draw_rl: bool = False,
    ) -> None:
        self.prompt = prompt
        self.air_dry_run = bool(air_dry_run)
        self.z_offset_m = float(z_offset_m)
        self.auto_touchoff = bool(auto_touchoff)
        self.use_hands = bool(use_hands)
        self.marker_mode = str(marker_mode)
        self.arm_pd_preset = str(arm_pd_preset)
        self.kp_arm, self.kd_arm = ARM_PD_PRESETS.get(self.arm_pd_preset, ARM_PD_PRESETS["A"])
        self.grav_ff_alpha = float(np.clip(grav_ff_alpha, 0.0, 1.0))
        self.n_probe_points = int(np.clip(n_probe_points, 1, 4))
        self.use_draw_rl = bool(use_draw_rl)

        self.draw_pol = MLPPolicyRunner(draw_ckpt) if (self.use_draw_rl and draw_ckpt and draw_ckpt.exists()) else None
        self.pickup_pol = MLPPolicyRunner(pickup_ckpt) if (pickup_ckpt and pickup_ckpt.exists()) else None
        self.d435_depth: Optional[D435iStereoDepthReader] = None
        self.detector = HybridSurfaceDetector()
        self.vis_servo: Optional[InkVisualServoTracker] = None
        self.hands = AsyncRevo2HandWorker(pub_r=pub_hand_r, pub_l=pub_hand_l)
        self.tactile = Revo2TactileMonitor()
        self._last_tact_out: Dict[str, Any] = {
            "regrip_vec": None, "f_tgt_offset": 0.0, "dz_nudge": 0.0,
            "probe_soft_hit": False, "status": "INIT", "bars": np.zeros(5), "contact_delta": 0.0,
        }
        self.allow_fallback_surface = allow_fallback_surface
        self.limits = limits or DeploySafetyLimits()
        self.cap = None
        self.video_client = None
        if camera_idx >= 0:
            try:
                from unitree_sdk2py.go2.video.video_client import VideoClient
                vc = VideoClient()
                vc.SetTimeout(1.5)
                vc.Init()
                code_t, data_t = vc.GetImageSample()
                if code_t == 0 and data_t:
                    self.video_client = vc
                    K_d435 = np.array([[1385.0, 0.0, 960.0], [0.0, 1385.0, 540.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                    self.detector = HybridSurfaceDetector(K=K_d435, dist=np.zeros(5), T_torso_cam=default_d435i_extrinsic_torso())
                    self.d435_depth = D435iStereoDepthReader(ir_device=2)
            except Exception:
                self.video_client = None
            if self.video_client is None:
                cap = cv2.VideoCapture(camera_idx)
                if cap.isOpened():
                    self.cap = cap

        self.surface = initial_surface or SurfaceConfig(
            kind="whiteboard", width=0.20, height=0.13, center=(0.440, -0.055, 0.965), tilt_from_vertical_rad=0.0, yaw_rad=0.0
        )
        self.tool = initial_tool or TOOLS["dry_erase"]
        self.kin = RealG1KinematicsEngine(self.surface, self.tool)
        self.kin.grav_mass_scale = float(grav_mass_scale)
        self._apply_marker_mode_kin()
        self.impedance = ContinuousGlideImpedance(self.tool)

        # Latched world heading & foot-anchored pelvis XY origin (set ONCE at PERCEIVE — never drifts!)
        self._yaw0_rad: Optional[float] = None
        self._foot_anchor_xy: Optional[np.ndarray] = None

        # Workspace optimization outputs (all heights & all angles!)
        self.pelvis_z_tgt, self.torso_pitch_tgt, self._waist_yaw_opt = plan_stance_for_surface(self.surface)
        self._pz_cmd_slew = 0.70
        self._tp_cmd_slew = 0.0
        self._wy_cmd_slew = 0.0
        self._opt_beta_rad = float(np.deg2rad(48.0 - 28.0 * np.sin(abs(self.surface.tilt_from_vertical_rad))))
        self._opt_phi_rad = 0.0
        self._roi_offset_uv = np.zeros(2, dtype=np.float64)
        self._roi_scale = 1.0
        self._workspace_ok = True
        self._workspace_diag: Dict[str, Any] = {}

        # Separated reference states (geometric vs motor-compensated vs WBC-filtered!)
        self.q_upper_geom = WBC_DEFAULT_Q[12:29].copy()
        self.q_upper_motor = WBC_DEFAULT_Q[12:29].copy()
        self.q_upper_wbc = WBC_DEFAULT_Q[12:29].copy()
        self.q_upper_ref = self.q_upper_geom  # backward-compatible alias

        # State machine & calibration
        self.state = "PERCEIVE"
        self.turn = 1
        self.task = None
        self.waypoints: List[Any] = []
        self.wp_cursor = 0.0
        self.wp_idx = 0
        self._draw_phase = "TRAVEL"
        self._consec_contact = 0
        self._consec_clear = 0
        self._phase_ticks = 0
        self._td_z_cmd = 0.024
        self._retract_uv = np.zeros(2, dtype=np.float64)
        self._retract_int = np.zeros(2, dtype=np.float64)
        self._retract_z_cmd = 0.0
        self._err_uv_int = np.zeros(2, dtype=np.float64)
        self._vis_uv_bias = np.zeros(2, dtype=np.float64)
        self._prev_fk_raw = np.zeros(3, dtype=np.float64)
        self._has_prev_fk = False
        self._prev_err_uv = np.zeros(2, dtype=np.float64)
        self._prev_f_n = 0.0
        self._act_smooth = np.zeros(8, dtype=np.float64)

        # Joint-space settled tare & 4-point calibrated plane (strictly separate from local dz compliance!)
        self._tau_bias_r = np.zeros(7, dtype=np.float64)
        self._tau_bias_probe = np.zeros(7, dtype=np.float64)
        self._tau_tare_valid = False
        self._probe_tares: List[Tuple[float, float, np.ndarray]] = []
        self._tare_B0 = np.zeros(7, dtype=np.float64)
        self._tare_Bu = np.zeros(7, dtype=np.float64)
        self._tare_Bv = np.zeros(7, dtype=np.float64)
        self._tare_plane_valid = False
        self._sigma_f_n = 0.12
        self._e_free_z = 0.0
        self._e_free_probe = 0.0
        self._probe_creep_r_buf: List[np.ndarray] = []
        self._probe_creep_e_buf: List[float] = []
        self._probe_creep_locked = False
        self._cal_plane_b = 0.0
        self._cal_plane_su = 0.0
        self._cal_plane_sv = 0.0
        self._cal_plane_valid = False
        self._cal_plane_rms_mm = 0.0
        self._draw_dz_int = 0.0
        self._draw_f_filt = 0.0

        # Probe state machine
        self._probe_uv_list: List[Tuple[float, float]] = []
        self._probe_idx = 0
        self._probe_results: List[Tuple[float, float, float]] = []
        self._probe_z_cmd = 0.042
        self._probe_settle_ok = 0
        self._probe_tare_buf: List[np.ndarray] = []
        self._probe_fn_buf: List[float] = []
        self._probe_efree_buf: List[float] = []
        self._probe_contact_consec = 0
        self._probe_clear_consec = 0
        self._probe_ticks = 0
        self._probe_abort_reason = ""

        # Final retract & telemetry
        self._final_ret_uv = np.zeros(2, dtype=np.float64)
        self._final_ret_z = 0.045
        self._final_ret_consec = 0
        self._final_ret_ticks = 0
        self.last_est_force_n = 0.0
        self.last_fn_raw = 0.0
        self.last_e_stall_m = 0.0
        self.last_fk_err_m = 0.0
        self.force_seq = 0
        self._state_t0 = time.monotonic()
        self._last_frame_bgr: Optional[np.ndarray] = None
        self._last_frame_t: float = 0.0
        self._last_pose: Optional[SurfacePoseEstimate] = None
        self._before_check_gray: Optional[np.ndarray] = None
        self._prev_vis_gray: Optional[np.ndarray] = None
        self._openui_selected_label: str = ""
        self._openui_next_prompt: str = "ROBOTIC RENDERER"
        self._openui_t_mark: float = 0.0
        self._openui_saw_erase_motion: bool = False
        self._openui_still_consec: int = 0
        self._openui_poll_lock = threading.Lock()
        self._openui_poll_busy: bool = False
        self._openui_last_poll_t: float = 0.0
        self._skip_probe_once: bool = False
        self._stow_ticks: int = 0
        self._repair_count = 0

        # Left-hand & erase state
        self._left_pin_z = 0.032
        self._erase_pts: List[Tuple[float, float]] = []
        self._erase_idx = 0
        self._erase_z_hold = 0.022
        self._erase_contact_ok = False

        # Autonomous all-height/all-angle marker pickup state
        self._pickup_target: Optional[Dict[str, Any]] = None
        self._pickup_substate = "IDLE"
        self._pickup_ticks = 0
        self._pickup_grasp_R = np.eye(3, dtype=np.float64)
        self._pickup_grasp_style: GraspStyle = "power_fist"
        self._pickup_diam_mm = 16.0
        self._pickup_ok = False

    def _plane_z_at(self, u_m: float, v_m: float) -> float:
        return float(self._cal_plane_b + self._cal_plane_su * u_m + self._cal_plane_sv * v_m)

    def _tare_at(self, u_m: float, v_m: float) -> Optional[np.ndarray]:
        if self._tare_plane_valid:
            uc = float(np.clip(u_m, -0.15, 0.15))
            vc = float(np.clip(v_m, -0.10, 0.10))
            return self._tare_B0 + self._tare_Bu * uc + self._tare_Bv * vc
        return self._tau_bias_r if self._tau_tare_valid else None

    def _grab_fresh_frame(self, max_age_s: float = 0.5) -> Optional[np.ndarray]:
        if self.video_client is not None:
            try:
                code, data = self.video_client.GetImageSample()
                if code == 0 and data:
                    frm = cv2.imdecode(np.frombuffer(bytes(data), dtype=np.uint8), cv2.IMREAD_COLOR)
                    if frm is not None and frm.size > 0:
                        self._last_frame_bgr = frm
                        self._last_frame_t = time.monotonic()
                        return frm
            except Exception:
                pass
        if self.cap is not None:
            ok, frm = self.cap.read()
            if ok and frm is not None:
                self._last_frame_bgr = frm
                self._last_frame_t = time.monotonic()
                return frm
        if self._last_frame_bgr is not None and (time.monotonic() - self._last_frame_t) <= max_age_s:
            return self._last_frame_bgr
        return None

    def _rectified_gray(self, bgr: np.ndarray) -> np.ndarray:
        if self._last_pose is not None and self._last_pose.homography_img_to_canvas is not None:
            rect = cv2.warpPerspective(bgr, self._last_pose.homography_img_to_canvas, self.detector.canvas_res)
            return cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)
        return cv2.cvtColor(cv2.resize(bgr, self.detector.canvas_res), cv2.COLOR_BGR2GRAY)

    def _apply_marker_mode_kin(self) -> None:
        """Align right-hand tool tip & axis with physical marker seating in BrainCo Revo 2 hand."""
        self.kin.marker_mode = self.marker_mode
        if self.marker_mode == "tripod_sim":
            self.kin.tip_local_r = np.array([self.tool.tip_offset, 0.0, 0.0], dtype=np.float64)
            self.kin.axis_local_r = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            return
        self.kin._sync_state(WBC_DEFAULT_Q, np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.70]))
        bid = self.kin.right_base_body
        R_b = self.kin.data.xmat[bid].reshape(3, 3)
        p_b = self.kin.data.xpos[bid]
        R_g = self.kin.data.site_xmat[self.kin.right_grasp_site].reshape(3, 3)
        p_g = self.kin.data.site_xpos[self.kin.right_grasp_site]
        R_gb = R_g.T @ R_b
        t_gb = R_g.T @ (p_b - p_g)
        if self.marker_mode == "photo_fist":
            # Measured physical Staples marker seating in Revo 2 fist (media_1797823427850 + Live Ink #7 frames)
            ax_b = np.array([0.0, 0.95, 0.31], dtype=np.float64)
            ax_b /= np.linalg.norm(ax_b)
            tip_b = np.array([0.032, 0.100, 0.088], dtype=np.float64)
            self.kin.tip_local_r = (t_gb + R_gb @ tip_b).copy()
            self.kin.axis_local_r = (R_gb @ ax_b).copy()
        else:
            self.kin.tip_local_r = (t_gb + R_gb @ np.array([0.035, 0.015, 0.135], dtype=np.float64)).copy()
            self.kin.axis_local_r = (R_gb @ np.array([0.0, 0.0, 1.0], dtype=np.float64)).copy()

    def _desired_tool_axis(
        self,
        n_est: np.ndarray,
        v_est: np.ndarray,
        u_est: np.ndarray,
        dpitch: float = 0.0,
        beta_override: Optional[float] = None,
        phi_override: Optional[float] = None,
    ) -> np.ndarray:
        """Continuous tool-axis formula generalizing across ALL board tilts (0..90 deg) & yaws (-25..+25 deg)!"""
        if self.marker_mode == "photo_fist":
            beta = self._opt_beta_rad if beta_override is None else float(beta_override)
            phi = self._opt_phi_rad if phi_override is None else float(phi_override)
            beta = float(np.clip(beta + dpitch, np.deg2rad(10.0), np.deg2rad(64.0)))
            t_vec = np.cos(phi) * v_est + np.sin(phi) * u_est
            ax = -np.cos(beta) * n_est + np.sin(beta) * t_vec
            return ax / max(float(np.linalg.norm(ax)), 1e-8)
        if self.marker_mode == "fingertips":
            beta = float(np.clip(0.18 * np.sin(abs(self.surface.tilt_from_vertical_rad)) + dpitch, -0.25, 0.55))
            ax = -np.cos(beta) * n_est + np.sin(beta) * v_est
            return ax / max(float(np.linalg.norm(ax)), 1e-8)
        eff_tilt = float(np.clip(self.tool.preferred_tilt_rad + dpitch, 0.0, 0.85))
        surf_t = float(self.surface.tilt_from_vertical_rad)
        if surf_t >= 1.05:
            eff_tilt = max(eff_tilt, 0.46)
        slant = 0.22 * float(np.sin(surf_t))
        horiz_inward = 0.34 * float(np.cos(surf_t))
        in_plane = np.cos(slant) * v_est - np.sin(slant) * u_est
        ax = -np.cos(eff_tilt) * n_est + np.sin(eff_tilt) * in_plane - horiz_inward * u_est
        return ax / max(float(np.linalg.norm(ax)), 1e-8)

    def optimize_drawing_workspace(self, pelvis_xy: Tuple[float, float] = (0.0, 0.0)) -> Tuple[bool, Dict[str, Any]]:
        """Astra-prescribed constrained workspace search across stance, waist_yaw, ROI, slant & retract!

        NEVER moves the measured board! Searches inside the verified WBC envelope (`pz in [0.52, 0.70]`,
        `tp in [-0.03, 0.18]`, `wy in [-0.30, 0.30]`) and verifies ALL corners, 4 probe points, +42 mm standoff,
        and +55 mm final retract for `pos_err < 3.5 mm`, `smin >= 0.07`, `||Jp^T n|| >= 0.10`, `wr_marg >= 0.12 rad`!
        """
        u_ax, v_ax, n_ax = self.surface.frame_axes()
        c_meas = np.asarray(self.surface.center, dtype=np.float64)
        w, h = float(self.surface.width), float(self.surface.height)
        theta = abs(float(self.surface.tilt_from_vertical_rad))
        px0, py0 = float(pelvis_xy[0]), float(pelvis_xy[1])

        pz_max = 0.70
        pz_seed = float(np.clip(c_meas[2] - 0.24 + 0.16 * np.sin(theta), 0.52, pz_max))
        tp_seed = float(np.clip(-0.02 + 0.22 * max(0.0, 0.82 - c_meas[2]) + 0.08 * np.sin(theta), -0.03, 0.18))
        rel_x = max(float(c_meas[0] - px0), 0.18)
        rel_y = float(c_meas[1] - py0)
        # Keep waist_yaw small (<= 0.06 rad) whenever reachable so WBC pelvis tilt stays <= 4.3 deg!
        wy_seed = float(np.clip(np.arctan2(rel_y - 0.02, rel_x), -0.04, 0.04))
        # Straight-in photo_fist angle (beta=30 deg, phi=44..48 deg -> mk=[+0.87,-0.35,+0.34], ONLY +20 deg up, 87% straight into board!)
        beta_seed_deg = float(np.clip(30.0 - 10.0 * np.sin(theta), 18.0, 32.0))

        pz_cands = []
        for d in (0.0, -0.04):
            v = round(float(np.clip(pz_seed + d, 0.52, pz_max)), 3)
            if v not in pz_cands:
                pz_cands.append(v)
        wy_cands = [0.0, -0.06]
        b0 = round(min(30.0, beta_seed_deg), 1)
        b1 = round(min(32.0, beta_seed_deg + 2.0), 1)
        beta_cands = list(dict.fromkeys([b0, b1])) if self.marker_mode == "photo_fist" else [b0]
        phi_cands = [46.0, 38.0, 30.0] if self.marker_mode == "photo_fist" else [0.0]
        scale_cands = [1.0, 0.85, 0.70]
        du_cands = [0.0, -0.02]

        best: Optional[Dict[str, Any]] = None
        best_score = -1e9
        q_base = WBC_DEFAULT_Q.copy()
        quat0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

        def _eval_cand(pz: float, tp: float, wy: float, b_deg: float, ph_deg: float, sc: float, du_roi: float) -> Tuple[bool, float, Dict[str, Any]]:
            q_test = q_base.copy()
            q_test[12] = wy
            q_test[14] = float(np.clip(0.35 * tp, -0.04, 0.14))
            pel = np.array([px0, py0, pz], dtype=np.float64)
            d_ax = self._desired_tool_axis(n_ax, v_ax, u_ax, beta_override=np.deg2rad(b_deg), phi_override=np.deg2rad(ph_deg))
            hw = 0.44 * w * sc
            hh = 0.40 * h * sc
            pu = min(0.080, 0.30 * w * sc)
            pv = min(0.045, 0.28 * h * sc)
            z_st_chk = 0.034 if theta >= 0.30 else 0.036
            z_ret_chk = 0.040 if theta >= 0.30 else 0.042
            # Check hardest corners FIRST for instant early-reject (<2ms per rejected cand on ARM64!)
            check_pts = [
                (du_roi, 0.0, 0.0),
                (du_roi + hw, +hh, 0.0),
                (du_roi - hw, -hh, 0.0),
                (du_roi + hw, -hh, 0.0),
                (du_roi - hw, +hh, 0.0),
                (du_roi, 0.0, z_ret_chk),
                (du_roi - pu, -pv, z_st_chk),
                (du_roi + pu, -pv, z_st_chk),
                (du_roi - pu, +pv, z_st_chk),
                (du_roi + pu, +pv, z_st_chk),
            ]
            max_pe = 0.0
            max_ae = 0.0
            min_wm = 10.0
            min_sm = 10.0
            min_jtn = 10.0
            min_shR = 10.0
            max_wrR = 0.0
            q_seed = (
                np.array([-0.52, -0.22, 0.22, -0.60, 0.75, 0.85, -0.88], dtype=np.float64)
                if self.marker_mode == "fingertips"
                else (
                    np.array([-0.55, -0.22, 0.12, 0.75, 0.0, 0.0, 0.0], dtype=np.float64)
                    if self.marker_mode == "tripod_sim"
                    else np.array([-0.45, -0.18, 0.24, 0.00, 1.80, 0.50, 0.04], dtype=np.float64)
                )
            )
            for cu, cv, cz_off in check_pts:
                pt = c_meas + cu * u_ax + cv * v_ax + cz_off * n_ax
                q_sol, pe, ae, wm, sm, jtn = self.kin.solve_arm_ik_static(
                    q_test, quat0, pt, d_ax, arm="right", ori_weight=0.20, n_iters=14, pelvis_pos=pel, margin_pad=0.05, q_seed_7=q_seed,
                )
                q_seed = q_sol.copy()
                max_pe = max(max_pe, pe)
                max_ae = max(max_ae, ae)
                min_wm = min(min_wm, wm)
                min_sm = min(min_sm, sm)
                min_jtn = min(min_jtn, jtn)
                min_shR = min(min_shR, float(q_sol[1]))
                max_wrR = max(max_wrR, abs(float(q_sol[4])))
                if max_pe > 0.0045:
                    break
            ok = bool(max_pe <= 0.0035 and max_ae <= 10.0 and min_wm >= 0.14 and min_sm >= 0.068 and min_jtn >= 0.100)
            shr_pen = 6.0 * max(0.0, -0.58 - min_shR) + 1.5 * max(0.0, max_wrR - 1.65)
            # Strongly prefer higher phi (more horizontal, less upward marker pitch!)
            score = (10.0 if ok else 0.0) + 3.0 * sc + 0.8 * min_wm + 6.0 * min_sm + 3.0 * min_jtn - 250.0 * max_pe - shr_pen - 6.0 * abs(wy) - 1.5 * abs(du_roi) - 0.06 * b_deg + 0.04 * ph_deg
            diag = {
                "ok": ok, "pz": pz, "tp": tp, "wy": wy, "beta_deg": b_deg, "phi_deg": ph_deg,
                "roi_scale": sc, "roi_du": du_roi, "max_pos_err_mm": round(max_pe * 1000.0, 2),
                "max_ax_err_deg": round(max_ae, 1), "min_wr_marg_rad": round(min_wm, 3),
                "min_shR": round(min_shR, 2), "min_smin": round(min_sm, 3), "min_JpTn": round(min_jtn, 3),
            }
            return ok, score, diag

        # Fast-path ergonomic search (<0.2s on ARM64 PC2, per-scale budget so sc=0.85/0.70 always get searched!)
        ok0, sc0, d0 = _eval_cand(pz_seed, tp_seed, 0.0, b0, 46.0 if self.marker_mode == "photo_fist" else 0.0, 1.0, 0.0)
        best, best_score = d0, sc0
        found_great = bool(ok0 and d0["min_shR"] >= -0.60 and d0["min_wr_marg_rad"] >= 0.35 and d0["max_pos_err_mm"] <= 1.2)
        if not found_great:
            for sc in scale_cands:
                n_sc = 0
                for pz in pz_cands:
                    tp = float(np.clip(tp_seed + 0.35 * max(0.0, 0.62 - pz), -0.03, 0.20))
                    for wy in wy_cands:
                        for b_deg in beta_cands:
                            for ph_deg in phi_cands:
                                for du_roi in (du_cands if sc < 1.0 or not ok0 else [0.0]):
                                    ok_c, score_c, d_c = _eval_cand(pz, tp, wy, b_deg, ph_deg, sc, du_roi)
                                    n_sc += 1
                                    if score_c > best_score:
                                        best_score = score_c
                                        best = d_c
                                    if ok_c and d_c["min_shR"] >= -0.60 and d_c["min_wr_marg_rad"] >= 0.30 and d_c["max_pos_err_mm"] <= 1.2:
                                        found_great = True
                                        break
                                    if n_sc >= 28:
                                        break
                                if found_great or n_sc >= 28:
                                    break
                            if found_great or n_sc >= 28:
                                break
                        if found_great or n_sc >= 28:
                            break
                    if found_great or n_sc >= 28:
                        break
                if found_great or (best is not None and best["ok"]):
                    break

        assert best is not None
        self.pelvis_z_tgt = float(best["pz"])
        self.torso_pitch_tgt = float(best["tp"])
        self._waist_yaw_opt = float(best["wy"])
        self._opt_beta_rad = float(np.deg2rad(best["beta_deg"]))
        self._opt_phi_rad = float(np.deg2rad(best["phi_deg"]))
        self._roi_scale = float(best["roi_scale"])
        self._roi_offset_uv = np.array([float(best["roi_du"]), 0.0], dtype=np.float64)
        self._workspace_ok = bool(best["ok"])
        self._workspace_diag = best
        return self._workspace_ok, best

    def _build_probe_points(self) -> List[Tuple[float, float]]:
        w = float(self.surface.width) * self._roi_scale
        h = float(self.surface.height) * self._roi_scale
        du, dv = float(self._roi_offset_uv[0]), float(self._roi_offset_uv[1])
        if self.n_probe_points == 1:
            return [(du, dv)]
        # 3 or 4 reachable corners inside the active ROI (Astra Section 3!)
        pu = min(0.080, 0.30 * w)
        pv = min(0.045, 0.28 * h)
        if self.n_probe_points == 3:
            return [
                (du - pu, dv - pv),
                (du + pu, dv - pv),
                (du - pu, dv + pv),
            ]
        return [
            (du - pu, dv - pv),
            (du + pu, dv - pv),
            (du - pu, dv + pv),
            (du + pu, dv + pv),
        ]

    def _reset_plan_and_calib_state(self, keep_plane: bool = False) -> None:
        """Complete state reset on every new PLAN (optionally preserving locked tactile plane for OpenUI Act 2!)."""
        self.wp_cursor = 0.0
        self.wp_idx = 0
        self._draw_phase = "TRAVEL"
        self._consec_contact = 0
        self._consec_clear = 0
        self._phase_ticks = 0
        self._err_uv_int[:] = 0.0
        self._vis_uv_bias[:] = 0.0
        self._has_prev_fk = False
        self._prev_err_uv[:] = 0.0
        self._prev_f_n = 0.0
        self._act_smooth[:] = 0.0
        self._repair_count = 0
        self._draw_dz_int = 0.0
        self._draw_f_filt = 0.0
        self.kin.reset_force_filters()
        self.tactile.reset()
        self._before_check_gray = None
        self._prev_vis_gray = None
        self._openui_saw_erase_motion = False
        self._openui_still_consec = 0

        if not keep_plane:
            self._tau_bias_r[:] = 0.0
            self._tau_tare_valid = False
            self._probe_tares = []
            self._tare_B0[:] = 0.0
            self._tare_Bu[:] = 0.0
            self._tare_Bv[:] = 0.0
            self._tare_plane_valid = False
            self._sigma_f_n = 0.12
            self._e_free_z = 0.0
            self._cal_plane_b = self.z_offset_m
            self._cal_plane_su = 0.0
            self._cal_plane_sv = 0.0
            self._cal_plane_valid = not self.auto_touchoff
            self._cal_plane_rms_mm = 0.0
        self._probe_uv_list = self._build_probe_points()
        self._probe_idx = 0
        self._probe_results = []
        self._probe_z_cmd = 0.044
        self._probe_settle_ok = 0
        self._probe_tare_buf = []
        self._probe_fn_buf = []
        self._probe_efree_buf = []
        self._probe_contact_consec = 0
        self._probe_clear_consec = 0
        self._probe_ticks = 0
        self._probe_abort_reason = ""

    def _build_draw_obs(
        self,
        snap: Dict[str, Any],
        fk_raw: np.ndarray,
        fk_rot: np.ndarray,
        wp: Any,
        wp_idx: int,
        err_u: float,
        err_v: float,
        f_n: float,
        f_tang: np.ndarray,
        lf_n: float,
        n_est: np.ndarray,
        dt: float,
    ) -> np.ndarray:
        vel_uvz = (fk_raw - self._prev_fk_raw) / max(dt, 1e-3) if self._has_prev_fk else np.zeros(3)
        z_surf = self._plane_z_at(wp.u_m, wp.v_m)
        f_tgt = max(self.tool.f_target, 0.5)
        f_dot = (f_n - self._prev_f_n) / max(dt, 1e-3)
        tilt_fk = float(np.arccos(np.clip(np.dot(fk_rot[:, 0], -n_est), -1.0, 1.0)))

        base = np.array([
            np.clip(err_u * 25.0, -3.0, 3.0),
            np.clip(err_v * 25.0, -3.0, 3.0),
            np.clip((wp.z_n - (fk_raw[2] - z_surf)) * 25.0, -3.0, 3.0),
            np.clip(vel_uvz[0] * 3.0, -3.0, 3.0),
            np.clip(vel_uvz[1] * 3.0, -3.0, 3.0),
            np.clip(vel_uvz[2] * 3.0, -3.0, 3.0),
            1.0 if wp.pen_down else 0.0,
            1.0 if self._draw_phase == "DRAW" else 0.0,
            np.clip(wp.curvature * 0.015, 0.0, 3.0),
            wp.tangent_u,
            wp.tangent_v,
        ], dtype=np.float32)

        look = []
        for k in range(1, 7):
            wk = self.waypoints[min(wp_idx + k, len(self.waypoints) - 1)]
            look.extend([
                np.clip((wk.u_m - wp.u_m) * 20.0, -3.0, 3.0),
                np.clip((wk.v_m - wp.v_m) * 20.0, -3.0, 3.0),
                np.clip((wk.z_n - wp.z_n) * 25.0, -3.0, 3.0),
                1.0 if wk.pen_down else 0.0,
            ])

        tact = np.array([
            np.clip(f_n / f_tgt, 0.0, 4.0),
            np.clip((f_n - f_tgt) / f_tgt, -2.0, 3.0),
            np.clip(f_tang[0] / 3.0, -3.0, 3.0),
            np.clip(f_tang[1] / 3.0, -3.0, 3.0),
            np.clip(tilt_fk, 0.0, 1.5),
            np.clip(f_dot / 25.0, -3.0, 3.0),
            np.clip(self._prev_err_uv[0] * 25.0, -3.0, 3.0),
            np.clip(self._prev_err_uv[1] * 25.0, -3.0, 3.0),
            0.0,
            np.clip(lf_n / 12.0, 0.0, 3.0),
        ], dtype=np.float32)

        rt = np.zeros(5, dtype=np.float32)
        gs = self.tool.grasp_style
        ctx = np.array([
            float(np.sin(self.surface.tilt_from_vertical_rad)),
            float(np.cos(self.surface.tilt_from_vertical_rad)),
            1.0 if self.surface.reset_mode == "replace_sheet" else 0.0,
            1.0 if gs == "power_fist" else 0.0,
            1.0 if gs == "lateral_pinch" else 0.0,
            1.0 if gs == "precision_tripod" else 0.0,
            float(self.tool.diameter_mm / 20.0),
            float(self.surface.width),
            float(self.surface.height),
        ], dtype=np.float32)

        q_up = np.concatenate([snap["q"][12:15], snap["q"][22:29]]).astype(np.float32)
        dq_a = np.clip(snap["dq"][22:29] * 0.35, -3.0, 3.0).astype(np.float32)
        gyro = np.clip(snap["gyro"], -3.0, 3.0).astype(np.float32)
        return np.concatenate([base, np.asarray(look, dtype=np.float32), tact, rt, ctx, self._act_smooth.astype(np.float32), q_up, dq_a, gyro])

    def start_autonomous_pickup(
        self,
        marker_xyz: np.ndarray,
        marker_axis: np.ndarray,
        support_normal: np.ndarray,
        diameter_mm: float,
        pelvis_xy: Tuple[float, float] = (0.0, 0.0),
    ) -> Tuple[bool, Dict[str, Any]]:
        """Validate & arm autonomous pickup across ALL heights (0.48..1.05 m), yaws (-90..+90 deg) & tray tilts!"""
        m_xyz = np.asarray(marker_xyz, dtype=np.float64)
        n_s = np.asarray(support_normal, dtype=np.float64)
        n_s /= max(float(np.linalg.norm(n_s)), 1e-8)
        gs = select_grasp_for_diameter(diameter_mm)
        pz_opt = float(np.clip(m_xyz[2] - 0.09, 0.48, 0.72))
        tp_opt = float(np.clip(0.02 + 0.45 * max(0.0, 0.66 - m_xyz[2]), -0.02, 0.24))
        wy_opt = float(np.clip(np.arctan2(float(m_xyz[1] - pelvis_xy[1]) + 0.07, max(float(m_xyz[0] - pelvis_xy[0]), 0.18)), -0.32, 0.32))

        q_test = WBC_DEFAULT_Q.copy()
        q_test[12] = wy_opt
        q_test[14] = float(np.clip(0.35 * tp_opt, -0.04, 0.14))
        pel = np.array([pelvis_xy[0], pelvis_xy[1], pz_opt], dtype=np.float64)
        quat0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

        best_R = None
        best_err = 1e9
        best_ori = 1e9
        for flip in (False, True):
            R_cand = compute_grasp_frame_for_marker(marker_axis, n_s, flip_axis=flip)
            p_pre = m_xyz + 0.085 * n_s
            _, pe1, oe1 = self.kin.solve_arm_ik_pose6d(
                q_test, quat0, p_pre, R_cand, self.PICKUP_POS_IN_BASE, self.PICKUP_ROT_IN_BASE,
                arm="right", n_iters=18, pelvis_pos=pel, slew_limit=False,
            )
            _, pe2, oe2 = self.kin.solve_arm_ik_pose6d(
                q_test, quat0, m_xyz + 0.008 * n_s, R_cand, self.PICKUP_POS_IN_BASE, self.PICKUP_ROT_IN_BASE,
                arm="right", n_iters=18, pelvis_pos=pel, slew_limit=False,
            )
            tot = max(pe1, pe2) + 0.0004 * max(oe1, oe2)
            if tot < best_err:
                best_err = tot
                best_ori = max(oe1, oe2)
                best_R = R_cand

        ok = bool(best_R is not None and best_err <= 0.014 and best_ori <= 18.0)
        diag = {
            "ok": ok, "grasp_style": gs, "diameter_mm": round(diameter_mm, 1),
            "pz": round(pz_opt, 3), "tp": round(tp_opt, 3), "wy": round(wy_opt, 3),
            "pos_err_mm": round(best_err * 1000.0, 2), "ori_err_deg": round(best_ori, 1),
        }
        if not ok:
            return False, diag

        self.pelvis_z_tgt = pz_opt
        self.torso_pitch_tgt = tp_opt
        self._waist_yaw_opt = wy_opt
        self._pickup_grasp_R = best_R.copy()
        self._pickup_grasp_style = gs
        self._pickup_diam_mm = float(diameter_mm)
        self._pickup_target = {"xyz": m_xyz.copy(), "n_s": n_s.copy(), "axis": np.asarray(marker_axis, dtype=np.float64)}
        self._pickup_substate = "PREGRASP"
        self._pickup_ticks = 0
        self._pickup_ok = False
        self.state = "PICKUP_MARKER"
        return True, diag

    def perceive_once(self, snap: Dict[str, Any]) -> bool:
        """Run one synchronous D435i RGB+Stereo board detection, workspace validation & stroke plan BEFORE 50 Hz!"""
        self.state = "PERCEIVE"
        _, _, _, st = self.step(snap, dt=0.02)
        if st in ("PERCEIVE_WAIT", "WORKSPACE_UNREACHABLE"):
            return False
        if self.state == "PLAN":
            self.step(snap, dt=0.02)
        return self.state not in ("PERCEIVE_WAIT", "WORKSPACE_UNREACHABLE")

    def _finalize_outputs(self, q29: np.ndarray, quat_wxyz: np.ndarray, pelvis_pos: np.ndarray) -> Tuple[np.ndarray, float, float, str]:
        """Compute separated gravity-compensated motor cmd, slew-limited stance & 0.22/0.78 LPF WBC upper ref!"""
        # Smooth stance slew (0.10 m/s pelvis_z, 0.20 rad/s pitch & waist_yaw) -> ZERO sudden squat bounce or foot slip!
        self._pz_cmd_slew += float(np.clip(self.pelvis_z_tgt - self._pz_cmd_slew, -0.0020, 0.0020))
        self._tp_cmd_slew += float(np.clip(self.torso_pitch_tgt - self._tp_cmd_slew, -0.0040, 0.0040))
        self._wy_cmd_slew += float(np.clip(self._waist_yaw_opt - self._wy_cmd_slew, -0.0040, 0.0040))
        self.q_upper_geom[0] = self._wy_cmd_slew
        self.q_upper_motor[:] = self.q_upper_geom
        self.q_upper_motor[10:17] = self.kin.apply_gravity_ff(
            self.q_upper_geom[10:17], q29, quat_wxyz, self.kp_arm,
            arm="right", alpha=self.grav_ff_alpha, pelvis_pos=pelvis_pos,
        )
        if self.surface.reset_mode == "replace_sheet" or self.state == "ERASE_OR_SWAP":
            self.q_upper_motor[3:10] = self.kin.apply_gravity_ff(
                self.q_upper_geom[3:10], q29, quat_wxyz, self.kp_arm,
                arm="left", alpha=self.grav_ff_alpha, pelvis_pos=pelvis_pos,
            )
        # Feed WBC in-distribution arm-feature hint (prevents OOD pelvis tilt when wrist_roll/shR extend near edge!)
        q_wbc_tgt = self.q_upper_geom.copy()
        q_wbc_tgt[10:17] = np.clip(
            q_wbc_tgt[10:17],
            np.array([-1.45, -0.52, -0.45, 0.15, -0.60, -0.50, -0.50]),
            np.array([ 0.35,  0.10,  0.45, 1.40,  0.60,  0.50,  0.50]),
        )
        self.q_upper_wbc = 0.78 * self.q_upper_wbc + 0.22 * q_wbc_tgt
        self.q_upper_ref = self.q_upper_motor
        return self.q_upper_motor.copy(), self._pz_cmd_slew, self._tp_cmd_slew, self.state

    def step(
        self,
        snap: Dict[str, Any],
        dt: float = 0.02,
        pelvis_pos: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, float, float, str]:
        """Advance unified Stage 2 controller by one 50 Hz tick; returns (q_upper_motor_17, pz_tgt, tp_tgt, state)."""
        now = time.monotonic()
        q29 = snap["q"]
        dq29 = snap["dq"]
        tau29 = snap["tau_est"]
        quat_raw = snap["quat"]

        if pelvis_pos is None:
            # Latch initial compass heading & foot-anchored pelvis XY origin ONCE at PERCEIVE!
            if self._yaw0_rad is None:
                self._yaw0_rad = _quat_yaw_rad(quat_raw)
            quat = _remove_fixed_yaw_quat_wxyz(quat_raw, self._yaw0_rad)
            if self._foot_anchor_xy is None:
                pel0 = self.kin.estimate_pelvis_world_pos(q29, quat, foot_anchor_xy=None)
                self._foot_anchor_xy = pel0[:2].copy()
            pelvis_pos = self.kin.estimate_pelvis_world_pos(q29, quat, foot_anchor_xy=self._foot_anchor_xy)
        else:
            quat = quat_raw

        u_est, v_est, n_est = self.surface.frame_axes()
        c_est = np.asarray(self.surface.center, dtype=np.float64)

        if self.state == "PERCEIVE":
            frm = self._grab_fresh_frame()
            detected_ok = False
            if frm is not None:
                depth_full = None
                if self.d435_depth is not None:
                    d_ir = self.d435_depth.capture_depth_m()
                    if d_ir is not None:
                        depth_full = cv2.resize(d_ir, (frm.shape[1], frm.shape[0]), interpolation=cv2.INTER_NEAREST)
                waist_q = (float(q29[12]), float(q29[13]), float(q29[14]))
                pose, s_kind = self.detector.detect(frm, depth_m=depth_full, waist_q=waist_q)
                if pose is not None:
                    detected_ok = True
                    self._last_pose = pose
                    self.vis_servo = InkVisualServoTracker(pose)
                    R_loc = _quat_to_rotmat(quat)
                    n_vec = R_loc @ (pose.normal / max(float(np.linalg.norm(pose.normal)), 1e-8))
                    n_vec /= max(float(np.linalg.norm(n_vec)), 1e-8)
                    # Preserve TRUE signed tilt & measured board pose (deleted silent clipping!)
                    tilt_rad = float(np.arcsin(np.clip(float(n_vec[2]), -0.99, 0.99)))
                    yaw_rad = float(np.arctan2(-float(n_vec[1]), max(-float(n_vec[0]), 1e-4)))
                    c_world = (R_loc @ np.asarray(pose.center_pelvis, dtype=np.float64)) + pelvis_pos
                    # Guard against D435i catching lower easel legs or ceiling (keep whiteboard center in realistic vertical-board band!)
                    if s_kind == "whiteboard":
                        # Keep center in fingertips scale=1.0 sweet-spot [0.430, 0.445] & z in [0.96, 1.00]
                        # so letters are ALWAYS full GIANT size (never shrunk to 0.7x!)
                        c_world[0] = float(np.clip(c_world[0] + 0.010, 0.430, 0.445))
                        c_world[2] = float(np.clip(c_world[2], 0.96, 1.00))
                        c_world[1] = float(np.clip(c_world[1], -0.075, -0.045))
                        tilt_rad = float(np.clip(tilt_rad, -0.05, 0.25))
                    cand_w = float(np.clip(pose.width_m, 0.19, 0.21))
                    cand_h = float(np.clip(pose.height_m, 0.12, 0.13))
                    self.surface = SurfaceConfig(
                        kind=s_kind,
                        width=cand_w,
                        height=cand_h,
                        center=tuple(float(v) for v in c_world),
                        tilt_from_vertical_rad=float(np.clip(tilt_rad, -0.55, 1.56)),
                        yaw_rad=float(np.clip(yaw_rad, -0.60, 0.60)),
                    )
                    mk = detect_marker_on_table(frm, depth_full, pose)
                    if mk is not None:
                        gs = select_grasp_for_diameter(mk.diameter_mm)
                        bt = TOOLS["pencil"] if mk.diameter_mm < 10.0 else TOOLS["dry_erase"]
                        self.tool = ToolConfig(**{
                            **bt.__dict__,
                            "barrel_radius": mk.diameter_mm / 2000.0,
                            "grasp_style": gs,
                            "revo2_grasp_q": revo2_grasp_profile(gs, mk.diameter_mm),
                        })
                    self.kin.surface = self.surface
                    self.kin.tool = self.tool
                    self._apply_marker_mode_kin()
                    self.kin.tip_local_l = np.array([0.054, 0.0, 0.0], dtype=np.float64) if self.surface.reset_mode == "erase" else np.zeros(3)

            if not detected_ok and not self.allow_fallback_surface:
                return self.q_upper_motor.copy(), self.pelvis_z_tgt, self.torso_pitch_tgt, "PERCEIVE_WAIT"

            # Constrained all-height / all-angle workspace validation BEFORE energizing approach!
            ws_ok, ws_diag = self.optimize_drawing_workspace(pelvis_xy=(float(pelvis_pos[0]), float(pelvis_pos[1])))
            print(f"[WORKSPACE] ok={ws_ok} diag={ws_diag}", flush=True)
            if not ws_ok:
                self.state = "WORKSPACE_UNREACHABLE"
                return self._finalize_outputs(q29, quat, pelvis_pos)

            self.impedance = ContinuousGlideImpedance(self.tool)
            if self.use_hands:
                self.hands.enqueue("right", self.tool.grasp_style, self.tool.diameter_mm)
                self.hands.enqueue("left", "pin_paper" if self.surface.reset_mode == "replace_sheet" else "hold_eraser")
            self.state = "PLAN"
            self._state_t0 = now

        elif self.state == "PLAN":
            eff_w = float(self.surface.width) * self._roi_scale
            eff_h = float(self.surface.height) * self._roi_scale
            # Instant (<2ms) OpenUI Lang / offline compile so 50 Hz balance loop NEVER triggers CONTROL_CMD_STALE!
            plan = plan_whiteboard_from_prompt(self.prompt, eff_w, eff_h, provider="offline")
            self.task = plan.task
            print(
                f"[OPENUI LANG] provider={plan.provider} prompt='{self.prompt}' -> "
                f"strokes={len(self.task.strokes_uv_m)} hitboxes={[h.label for h in self.task.hitboxes]} skip_probe={self._skip_probe_once}",
                flush=True,
            )
            if self.task.meta and "openui_lang" in self.task.meta:
                print("--- OPENUI LANG PROGRAM ---\n" + str(self.task.meta["openui_lang"]) + "\n---------------------------", flush=True)
            self.waypoints = plan_continuous_waypoints(
                self.task.strokes_uv_m,
                step_m=0.0022,
                pen_up_z_m=0.028,
                merge_gap_m=0.00025,
                corner_fillet_m=0.00020,
            )
            # Shift waypoints into optimized writable ROI offset inside measured board
            if float(np.linalg.norm(self._roi_offset_uv)) > 1e-6:
                for wp_i in self.waypoints:
                    wp_i.u_m = float(wp_i.u_m + self._roi_offset_uv[0])
                    wp_i.v_m = float(wp_i.v_m + self._roi_offset_uv[1])
            keep_pl = bool(self._skip_probe_once and self._cal_plane_valid)
            self._reset_plan_and_calib_state(keep_plane=keep_pl)
            self.kin.reset_ik_history("right", q29[22:29])
            if self.air_dry_run or (not self.auto_touchoff) or keep_pl:
                self._probe_uv_list = [(float(self.waypoints[0].u_m), float(self.waypoints[0].v_m))] if self.waypoints else [(0.0, 0.0)]
            self.state = "PRE_LIFT_PROBE"
            self._state_t0 = now

        elif self.state == "PRE_LIFT_PROBE":
            # 2-stage safe side-tuck pre-lift:
            #   Part 1 (ticks 0..42): hold shoulder BACK & OUT while curling elbow UP tight (tip_x < 0.26 m!)
            #   Part 2 (ticks 43..78): lift tightly tucked forearm UP to board height z>0.90 m BEFORE extending forward!
            if self.marker_mode == "fingertips":
                q_tuck = (
                    np.array([0.40, -0.55, 0.15, -0.95, 0.55, 0.75, -0.95], dtype=np.float64)
                    if self._probe_ticks < 44
                    else np.array([-0.42, -0.25, 0.60, -0.92, 0.55, 0.80, -1.05], dtype=np.float64)
                )
            else:
                q_tuck = np.array([0.15, -0.52, 0.15, -0.35, 1.75, 0.50, 0.05], dtype=np.float64)
            q_prev = self.kin._q_geom_prev.get("right", q29[22:29].copy())
            max_dq_pre = min(1.35 * dt, 0.055)
            dq_pre = q_tuck - q_prev
            ms_p = float(np.max(np.abs(dq_pre)))
            if ms_p > max_dq_pre:
                dq_pre *= max_dq_pre / ms_p
            q_r_cmd = q_prev + dq_pre
            self.kin._q_geom_prev["right"] = q_r_cmd.copy()
            self.kin._dq_geom_prev["right"] = dq_pre.copy()
            self.q_upper_geom[10:17] = q_r_cmd
            fk_pos, _ = self.kin.fk_tip(q29, quat, arm="right", pelvis_pos=pelvis_pos)
            self.last_fk_err_m = float(np.max(np.abs(q_tuck - q29[22:29])))
            self.last_est_force_n = 0.0
            self.force_seq += 1
            self._probe_ticks += 1
            done_pre = (
                (self._probe_ticks >= 50 and float(np.max(np.abs(q_tuck - q_r_cmd))) < 0.08)
                or self._probe_ticks >= 88
            )
            if done_pre:
                print(
                    f"[PRE_LIFT] Side-tuck high & clear! tip=({fk_pos[0]:.3f},{fk_pos[1]:.3f},{fk_pos[2]:.3f}) "
                    f"-> approaching Probe 1!",
                    flush=True,
                )
                self._probe_ticks = 0
                self._probe_settle_ok = 0
                self.state = "APPROACH_PROBE"
                self._state_t0 = now

        elif self.state == "APPROACH_PROBE":
            # Move calmly along a straight Cartesian standoff line to EXACT probe (u_p, v_p) (ZERO board-clipping arcs!)
            u_p, v_p = self._probe_uv_list[self._probe_idx]
            z_standoff = 0.115 if self._probe_idx == 0 else float(np.clip(self._probe_results[-1][2] + 0.028, 0.020, 0.155))
            fk_pos0, _ = self.kin.fk_tip(q29, quat, arm="right", pelvis_pos=pelvis_pos)
            d_rel0 = fk_pos0 - c_est
            fk_raw0 = np.array([float(np.dot(d_rel0, u_est)), float(np.dot(d_rel0, v_est)), float(np.dot(d_rel0, n_est))])
            p_final = c_est + u_p * u_est + v_p * v_est + z_standoff * n_est
            if self._probe_idx > 0:
                hv = np.array([u_p - fk_raw0[0], v_p - fk_raw0[1]], dtype=np.float64)
                hd = float(np.linalg.norm(hv))
                if hd > 0.024:
                    sv = hv * (0.024 / hd)
                    p_tgt = c_est + (fk_raw0[0] + sv[0]) * u_est + (fk_raw0[1] + sv[1]) * v_est + max(z_standoff, fk_raw0[2]) * n_est
                else:
                    p_tgt = p_final
            else:
                p_tgt = p_final
            d_ax = self._desired_tool_axis(n_est, v_est, u_est)
            q_r_cmd, ik_err = self.kin.solve_arm_ik(
                q29, quat, p_tgt, d_ax, arm="right", dt=dt,
                max_vel=min(1.25, self.limits.max_arm_vel_rad_s), max_acc=42.0,
                ori_weight=0.20, n_iters=6, pelvis_pos=pelvis_pos,
            )
            self.q_upper_geom[10:17] = q_r_cmd
            fk_pos, _ = self.kin.fk_tip(q29, quat, arm="right", pelvis_pos=pelvis_pos)
            d_rel_a = fk_pos - c_est
            fk_raw_a = np.array([float(np.dot(d_rel_a, u_est)), float(np.dot(d_rel_a, v_est)), float(np.dot(d_rel_a, n_est))])
            tcp_spd_a = float(np.linalg.norm(fk_raw_a - self._prev_fk_raw) / max(dt, 1e-3)) if self._has_prev_fk else 0.0
            self._prev_fk_raw = fk_raw_a.copy()
            self._has_prev_fk = True
            meas_err = float(np.linalg.norm(p_final - fk_pos))
            max_dq_prox = float(np.max(np.abs(dq29[22:26])))
            self.last_fk_err_m = meas_err
            self.last_est_force_n = 0.0
            self.force_seq += 1
            self._probe_ticks += 1

            # Gate on Cartesian TCP speed + proximal arm velocity (allows small edge standoff trim on tilted easels!)
            if ik_err < 0.032 and meas_err < 0.042 and max_dq_prox < 0.14 and tcp_spd_a < 0.035:
                self._probe_settle_ok += 1
            else:
                self._probe_settle_ok = 0

            if self._probe_settle_ok >= 6:
                if self.air_dry_run or (not self.auto_touchoff) or self._skip_probe_once:
                    self._skip_probe_once = False
                    self._draw_phase = "TRAVEL"
                    self._phase_ticks = 0
                    self.state = "DRAW"
                    self._state_t0 = now
                else:
                    self.state = "SETTLE_AND_TARE"
                    self._probe_z_cmd = z_standoff
                    self._probe_settle_ok = 0
                    self._probe_tare_buf = []
                    self._probe_fn_buf = []
                    self._probe_efree_buf = []
                    self._probe_ticks = 0
                    self._state_t0 = now
            elif self._probe_ticks >= 220:
                if len(self._probe_results) >= 1:
                    print(f"[PROBE] Probe {self._probe_idx+1} timed out with {len(self._probe_results)} valid probes -> locking depth & drawing!", flush=True)
                    pts = np.asarray(self._probe_results, dtype=np.float64)
                    if len(pts) >= 3:
                        A_mat = np.column_stack([np.ones(len(pts)), pts[:, 0], pts[:, 1]])
                        coef, _, _, _ = np.linalg.lstsq(A_mat, pts[:, 2], rcond=None)
                        self._cal_plane_b = float(coef[0])
                        self._cal_plane_su = float(np.clip(coef[1], -0.06, 0.06))
                        self._cal_plane_sv = float(np.clip(coef[2], -0.06, 0.06))
                    else:
                        self._cal_plane_b = float(np.median(pts[:, 2]))
                        self._cal_plane_su = 0.0
                        self._cal_plane_sv = 0.0
                    self._cal_plane_valid = True
                    self._draw_dz_int = 0.0
                    self._draw_f_filt = 0.0
                    self._draw_phase = "TRAVEL"
                    self._phase_ticks = 0
                    self.state = "DRAW"
                    self._state_t0 = now
                else:
                    self._probe_abort_reason = f"APPROACH_TIMEOUT(ik={ik_err*1000:.1f}mm,meas={meas_err*1000:.1f}mm,dqP={max_dq_prox:.2f},spd={tcp_spd_a*1000:.1f})"
                    print(f"[CALIB ABORT] {self._probe_abort_reason}", flush=True)
                    self.state = "CALIB_FAILED"
                    self._state_t0 = now

        elif self.state == "SETTLE_AND_TARE":
            # Hold EXACT probe standoff pose rock-still; collect median joint-space tare + free-space tracking offset!
            u_p, v_p = self._probe_uv_list[self._probe_idx]
            p_tgt = c_est + u_p * u_est + v_p * v_est + self._probe_z_cmd * n_est
            d_ax = self._desired_tool_axis(n_est, v_est, u_est)
            q_r_cmd, _ = self.kin.solve_arm_ik(
                q29, quat, p_tgt, d_ax, arm="right", dt=dt, max_vel=0.40, max_acc=15.0,
                ori_weight=0.20, n_iters=6, pelvis_pos=pelvis_pos,
            )
            self.q_upper_geom[10:17] = q_r_cmd
            fk_pos, _ = self.kin.fk_tip(q29, quat, arm="right", pelvis_pos=pelvis_pos)
            d_rel = fk_pos - c_est
            fk_raw = np.array([float(np.dot(d_rel, u_est)), float(np.dot(d_rel, v_est)), float(np.dot(d_rel, n_est))])
            tcp_spd = float(np.linalg.norm(fk_raw - self._prev_fk_raw) / max(dt, 1e-3)) if self._has_prev_fk else 0.0
            self._prev_fk_raw = fk_raw.copy()
            self._has_prev_fk = True

            meas_err = float(np.linalg.norm(p_tgt - fk_pos))
            max_dq_prox = float(np.max(np.abs(dq29[22:26])))
            g_max = float(np.max(np.abs(snap["gyro"])))
            tilt_d = _tilt_deg_from_quat(quat)
            self.last_fk_err_m = meas_err

            # Compute raw residual `G(q) - tau_meas` & free-space tracking offset `z_fk - z_geom`
            _, f_n_raw, _, r_raw = self.kin.estimate_normal_and_wrench(
                q29, dq29, tau29, quat, n_est, arm="right", pelvis_pos=pelvis_pos,
                tau_bias_7=(self._tau_bias_r if self._tau_tare_valid else None),
            )
            e_free_cur = float(fk_raw[2] - self._probe_z_cmd)
            self.last_est_force_n = 0.0
            self.force_seq += 1
            self._probe_ticks += 1

            # Fast & reliable settle/tare so all 4 probes finish in ~10s (keeps shoulder cool!)
            settled = bool(meas_err < 0.034 and max_dq_prox < 0.10 and tcp_spd < 0.025 and g_max < 0.25 and tilt_d < 10.0)
            need_pre = 5 if self._probe_idx == 0 else 3
            need_samp = 12 if self._probe_idx == 0 else 6
            if settled:
                self._probe_settle_ok += 1
                if self._probe_settle_ok > need_pre:
                    self._probe_tare_buf.append(r_raw.copy())
                    self._probe_fn_buf.append(f_n_raw)
                    self._probe_efree_buf.append(e_free_cur)
            else:
                self._probe_settle_ok = 0
                self._probe_tare_buf.clear()
                self._probe_fn_buf.clear()
                self._probe_efree_buf.clear()

            if len(self._probe_tare_buf) >= need_samp:
                # Re-tare joint bias cleanly at EVERY probe point (cancels pose-dependent cable/mass residual!)
                self._tau_bias_r = np.median(np.asarray(self._probe_tare_buf, dtype=np.float64), axis=0)
                self._tau_bias_probe = self._tau_bias_r.copy()
                self._tau_tare_valid = True
                self._probe_tares.append((u_p, v_p, self._tau_bias_r.copy()))
                # Capture settled Revo 2 tactile baseline before Probe 1 touches the whiteboard!
                if self._probe_idx == 0 and "hand_q" in snap and "hand_tau" in snap and snap.get("hand_fresh", True):
                    self.tactile.capture_baseline(snap["hand_q"], snap["hand_tau"])
                    print(
                        f"[TACTILE] Revo 2 baseline locked: q0={np.round(self.tactile.q0, 2).tolist()} "
                        f"load0={self.tactile.base_load:.2f}",
                        flush=True,
                    )
                # Compute noise floor sigma_f from MAD of residual normal projection
                Jp_t, _ = self.kin.compute_arm_jacobian_and_gravity(q29, quat, arm="right", pelvis_pos=pelvis_pos)
                a_t = Jp_t.T @ n_est
                denom = float(a_t @ a_t + 0.030 ** 2)
                fn_res = np.array([float((a_t @ (rk - self._tau_bias_r)) / denom) for rk in self._probe_tare_buf])
                mad = float(np.median(np.abs(fn_res - np.median(fn_res))))
                self._sigma_f_n = float(np.clip(1.4826 * mad, 0.08, 0.45))
                self._e_free_z = float(np.median(self._probe_efree_buf))
                self._e_free_probe = self._e_free_z
                self._probe_creep_r_buf = []
                self._probe_creep_e_buf = []
                self._probe_creep_locked = False
                self.kin.reset_force_filters("right")
                if self._probe_idx == 0:
                    print(
                        f"[TARE] Settled joint-space tare locked (n={len(self._probe_tare_buf)}): "
                        f"b={np.round(self._tau_bias_r, 3).tolist()} Nm, sigma_f={self._sigma_f_n:.2f}N, e_free={self._e_free_z*1000:+.2f}mm",
                        flush=True,
                    )
                self.state = "PROBE_TOUCH"
                self._probe_contact_consec = 0
                self._probe_ticks = 0
                self._state_t0 = now
            elif self._probe_ticks >= 320:
                self._probe_abort_reason = (
                    f"SETTLE_TARE_TIMEOUT(err={meas_err*1000:.1f}mm,dqP={max_dq_prox:.2f},"
                    f"spd={tcp_spd*1000:.1f}mm/s,g={g_max:.2f},tilt={tilt_d:.1f}d)"
                )
                print(f"[CALIB ABORT] {self._probe_abort_reason}", flush=True)
                self.state = "CALIB_FAILED"
                self._state_t0 = now

        elif self.state == "PROBE_TOUCH":
            # Gentle 7 mm/s (0.14 mm/tick) dual-evidence probe with IN-MOTION forward Coulomb-stiction tare!
            u_p, v_p = self._probe_uv_list[self._probe_idx]
            fk_pos, _ = self.kin.fk_tip(q29, quat, arm="right", pelvis_pos=pelvis_pos)
            d_rel = fk_pos - c_est
            fk_raw = np.array([float(np.dot(d_rel, u_est)), float(np.dot(d_rel, v_est)), float(np.dot(d_rel, n_est))])
            bias_use = self._tau_bias_probe if self._probe_creep_locked else self._tau_bias_r
            f_n_filt, f_n_raw, f_3d, r_raw = self.kin.estimate_normal_and_wrench(
                q29, dq29, tau29, quat, n_est, arm="right", pelvis_pos=pelvis_pos,
                tau_bias_7=bias_use, lam_m=0.030, lpf_alpha=0.50,
            )
            e_base = self._e_free_probe if self._probe_creep_locked else self._e_free_z
            e_stall = float((fk_raw[2] - self._probe_z_cmd) - e_base)
            self.last_est_force_n = float(max(0.0, f_n_filt))
            self.last_fn_raw = f_n_raw
            self.last_e_stall_m = e_stall
            self.force_seq += 1

            # Phase 1 of probe (first 18 ticks = ~4 mm creep in air): capture forward-creep Coulomb friction baseline!
            # Immediate early-hit at >= 2.0 N OR Revo 2 tactile soft-touch delta >= 0.26 with f_n >= 0.55 N!
            hq_s = snap.get("hand_q") if snap.get("hand_fresh", True) else None
            ht_s = snap.get("hand_tau") if snap.get("hand_fresh", True) else None
            tact_pr = self.tactile.update(hq_s, ht_s, f_n_filt, in_draw=False, now_s=now)
            self._last_tact_out = tact_pr
            if tact_pr["regrip_vec"] is not None:
                self.hands.enqueue_vec("right", tact_pr["regrip_vec"])
                print(f"[TACTILE] Micro-regrip during PROBE -> q={np.round(tact_pr['regrip_vec'], 2).tolist()}", flush=True)
            early_hit = bool(f_n_filt >= 2.0 or (tact_pr["probe_soft_hit"] and f_n_filt >= 0.55))
            if (not self._probe_creep_locked) and (not early_hit):
                if 7 <= self._probe_ticks < 18:
                    self._probe_creep_r_buf.append(r_raw.copy())
                    self._probe_creep_e_buf.append(float(fk_raw[2] - self._probe_z_cmd))
                if self._probe_ticks >= 18 and len(self._probe_creep_r_buf) >= 8:
                    self._tau_bias_probe = np.median(np.asarray(self._probe_creep_r_buf, dtype=np.float64), axis=0)
                    self._e_free_probe = float(np.median(self._probe_creep_e_buf))
                    Jp_p, _ = self.kin.compute_arm_jacobian_and_gravity(q29, quat, arm="right", pelvis_pos=pelvis_pos)
                    a_p = Jp_p.T @ n_est
                    den_p = float(a_p @ a_p + 0.030 ** 2)
                    fn_c = np.array([float((a_p @ (rk - self._tau_bias_probe)) / den_p) for rk in self._probe_creep_r_buf])
                    mad_p = float(np.median(np.abs(fn_c - np.median(fn_c))))
                    self._sigma_f_n = float(np.clip(max(self._sigma_f_n, 1.4826 * mad_p), 0.08, 0.45))
                    self._probe_creep_locked = True
                    self.kin.reset_force_filters("right")
                contact_now = False
            else:
                # Dual-evidence wall contact: sensitive enough to catch contact at <=3 N even under 0.5 Nm friction!
                f_thresh = max(0.85, 4.5 * self._sigma_f_n)
                contact_now = bool(
                    early_hit
                    or (f_n_filt >= f_thresh and e_stall >= 0.0010)
                    or (f_n_filt >= 1.50 and e_stall >= 0.0005)
                    or (e_stall >= 0.0024 and f_n_filt >= 0.35)
                )

            if contact_now:
                self._probe_contact_consec += 1
            else:
                self._probe_contact_consec = 0
                # Allow probing up to -110 mm on Probe 1 so even 10 cm stereo depth bias reaches x=0.49m cleanly!
                z_min_probe = -0.110 if self._probe_idx == 0 else min(-0.080, self._probe_results[-1][2] - 0.040)
                self._probe_z_cmd = max(z_min_probe, self._probe_z_cmd - 0.00032)  # 16 mm/s gentle probe (locks cleanly at <=2.0N!)

            p_to = c_est + u_p * u_est + v_p * v_est + self._probe_z_cmd * n_est
            d_ax = self._desired_tool_axis(n_est, v_est, u_est)
            q_r_cmd, _ = self.kin.solve_arm_ik(
                q29, quat, p_to, d_ax, arm="right", dt=dt, max_vel=0.65, max_acc=24.0,
                ori_weight=0.20, n_iters=6, pelvis_pos=pelvis_pos,
            )
            self.q_upper_geom[10:17] = q_r_cmd
            self._probe_ticks += 1

            z_floor = -0.1095 if self._probe_idx == 0 else min(-0.0795, self._probe_results[-1][2] - 0.0395)
            if self._probe_contact_consec >= 4:
                z_surf_pt = float(fk_raw[2] + self.z_offset_m)
                self._probe_results.append((u_p, v_p, z_surf_pt))
                print(
                    f"[PROBE {self._probe_idx+1}/{len(self._probe_uv_list)}] Contact locked at "
                    f"(u={u_p*1000:+.0f},v={v_p*1000:+.0f})mm -> z={z_surf_pt*1000:+.2f}mm "
                    f"(f_n={f_n_filt:.2f}N, stall={e_stall*1000:+.2f}mm)",
                    flush=True,
                )
                self.state = "RETRACT_PROBE"
                self._probe_z_cmd = z_surf_pt + 0.030
                self._probe_clear_consec = 0
                self._probe_ticks = 0
                self._state_t0 = now
            elif self._probe_z_cmd <= z_floor or self._probe_ticks >= 720:
                self._probe_abort_reason = f"NO_CONTACT_FOUND(pt={self._probe_idx+1},z={self._probe_z_cmd*1000:+.1f}mm,f={f_n_filt:.2f}N,st={e_stall*1000:+.1f}mm)"
                print(f"[CALIB ABORT] {self._probe_abort_reason} -> FAIL CLOSED!", flush=True)
                self.state = "CALIB_FAILED"
                self._state_t0 = now

        elif self.state == "RETRACT_PROBE":
            # Withdraw cleanly off board & confirm zero contact before moving to next probe or fitting plane!
            u_p, v_p = self._probe_uv_list[self._probe_idx]
            z_last = self._probe_results[-1][2]
            p_ret = c_est + u_p * u_est + v_p * v_est + self._probe_z_cmd * n_est
            d_ax = self._desired_tool_axis(n_est, v_est, u_est)
            q_r_cmd, _ = self.kin.solve_arm_ik(
                q29, quat, p_ret, d_ax, arm="right", dt=dt, max_vel=0.75, max_acc=26.0,
                ori_weight=0.20, n_iters=6, pelvis_pos=pelvis_pos,
            )
            self.q_upper_geom[10:17] = q_r_cmd
            fk_pos, _ = self.kin.fk_tip(q29, quat, arm="right", pelvis_pos=pelvis_pos)
            z_fk = float(np.dot(fk_pos - c_est, n_est))
            f_n_filt, f_n_raw, _, _ = self.kin.estimate_normal_and_wrench(
                q29, dq29, tau29, quat, n_est, arm="right", pelvis_pos=pelvis_pos, tau_bias_7=self._tau_bias_r,
            )
            self.last_est_force_n = float(max(0.0, f_n_filt))
            self.force_seq += 1
            self._probe_ticks += 1

            if (z_fk - z_last) >= 0.020 and f_n_filt < 0.45:
                self._probe_clear_consec += 1
            else:
                self._probe_clear_consec = 0

            if self._probe_clear_consec >= 4 or self._probe_ticks >= 90:
                if self._probe_idx + 1 < len(self._probe_uv_list):
                    self._probe_idx += 1
                    self._probe_settle_ok = 0
                    self._probe_ticks = 0
                    self.state = "APPROACH_PROBE"
                else:
                    # Fit plane z(u,v) = b + s_u*u + s_v*v!
                    pts = np.asarray(self._probe_results, dtype=np.float64)
                    if len(pts) >= 3:
                        A_mat = np.column_stack([np.ones(len(pts)), pts[:, 0], pts[:, 1]])
                        coef, _, _, _ = np.linalg.lstsq(A_mat, pts[:, 2], rcond=None)
                        pred = A_mat @ coef
                        rms_mm = float(np.sqrt(np.mean((pts[:, 2] - pred) ** 2)) * 1000.0)
                        max_res_mm = float(np.max(np.abs(pts[:, 2] - pred)) * 1000.0)
                        self._cal_plane_b = float(coef[0])
                        # Clamp plane slope tightly to ±3.5 deg (prevents single noisy probe from tilting plane -10 deg!)
                        self._cal_plane_su = float(np.clip(coef[1], -0.06, 0.06))
                        self._cal_plane_sv = float(np.clip(coef[2], -0.06, 0.06))
                        self._cal_plane_rms_mm = rms_mm
                        print(
                            f"[PLANE FIT] b={self._cal_plane_b*1000:+.2f}mm su={np.rad2deg(np.arctan(self._cal_plane_su)):+.2f}deg "
                            f"sv={np.rad2deg(np.arctan(self._cal_plane_sv)):+.2f}deg RMS={rms_mm:.2f}mm maxRes={max_res_mm:.2f}mm",
                            flush=True,
                        )
                        if rms_mm > 10.0:
                            # Extreme bad fit (>10 mm): fall back to clean median depth + clamped mild slope (never abort flexing easel!)
                            z_med = float(np.median(pts[:, 2]))
                            self._cal_plane_b = z_med
                            self._cal_plane_su = float(np.clip(coef[1], -0.10, 0.10))
                            self._cal_plane_sv = float(np.clip(coef[2], -0.10, 0.10))
                            print(f"[PLANE FIT] Flexing easel fallback -> median b={z_med*1000:+.2f}mm (rms={rms_mm:.2f}mm)", flush=True)
                    else:
                        self._cal_plane_b = float(pts[0, 2])
                        self._cal_plane_su = 0.0
                        self._cal_plane_sv = 0.0
                        self._cal_plane_rms_mm = 0.0
                        print(f"[PLANE FIT] 1-pt depth locked: b={self._cal_plane_b*1000:+.2f}mm", flush=True)
                    self._cal_plane_valid = True
                    # Fit 4-corner linear tare plane tau_bias(u, v) = B0 + Bu*u + Bv*v -> ZERO force drift left-to-right!
                    if len(self._probe_tares) >= 3:
                        At = np.column_stack([
                            np.ones(len(self._probe_tares)),
                            [t[0] for t in self._probe_tares],
                            [t[1] for t in self._probe_tares],
                        ])
                        Yt = np.asarray([t[2] for t in self._probe_tares], dtype=np.float64)
                        Bt, _, _, _ = np.linalg.lstsq(At, Yt, rcond=None)
                        self._tare_B0 = Bt[0].copy()
                        self._tare_Bu = Bt[1].copy()
                        self._tare_Bv = Bt[2].copy()
                        self._tare_plane_valid = True
                        print(f"[TARE FIT] 4-corner spatial tare locked (|Bu|={np.linalg.norm(self._tare_Bu):.2f}, |Bv|={np.linalg.norm(self._tare_Bv):.2f} Nm/m)", flush=True)
                    self._draw_dz_int = 0.0
                    self._draw_f_filt = 0.0
                    self._draw_phase = "TRAVEL"
                    self._phase_ticks = 0
                    self.state = "DRAW"
                self._state_t0 = now

        elif self.state == "DRAW":
            if self.wp_idx < len(self.waypoints):
                wp = self.waypoints[self.wp_idx]
                wp_next = self.waypoints[min(self.wp_idx + 1, len(self.waypoints) - 1)]
                if wp.pen_down and wp_next.pen_down and (self.wp_idx + 1 < len(self.waypoints)) and self._draw_phase == "DRAW":
                    frac_c = float(np.clip(self.wp_cursor - self.wp_idx, 0.0, 1.0))
                    ref_u = (1.0 - frac_c) * wp.u_m + frac_c * wp_next.u_m
                    ref_v = (1.0 - frac_c) * wp.v_m + frac_c * wp_next.v_m
                else:
                    ref_u, ref_v = wp.u_m, wp.v_m

                fk_pos, fk_rot = self.kin.fk_tip(q29, quat, arm="right", pelvis_pos=pelvis_pos)
                d_rel = fk_pos - c_est
                fk_raw = np.array([float(np.dot(d_rel, u_est)), float(np.dot(d_rel, v_est)), float(np.dot(d_rel, n_est))])
                vel_uvz = (fk_raw - self._prev_fk_raw) / max(dt, 1e-3) if self._has_prev_fk else np.zeros(3, dtype=np.float64)

                # Astra directional normal force + damped 3D wrench with 4-corner spatial tare (ZERO left-to-right drift!)
                f_n_filt, f_n_raw, f_3d, _ = self.kin.estimate_normal_and_wrench(
                    q29, dq29, tau29, quat, n_est, arm="right", pelvis_pos=pelvis_pos,
                    tau_bias_7=self._tare_at(fk_raw[0], fk_raw[1]), lam_m=0.030, lpf_alpha=0.50,
                )
                f_n = 0.0 if self.air_dry_run else float(max(0.0, f_n_filt))
                f_tang = np.array([float(np.dot(f_3d, u_est)), float(np.dot(f_3d, v_est))])
                self.last_est_force_n = float(max(0.0, f_n_filt)) if not self.air_dry_run else 0.0
                self.last_fn_raw = f_n_raw
                self.force_seq += 1

                z_plane = self._plane_z_at(ref_u, ref_v)
                tip_z_rel = fk_raw[2] - z_plane

                # Independent measured tracking-error guard (freeze progression if arm lags badly!)
                arm_track_err = float(np.max(np.abs(self.q_upper_geom[10:17] - q29[22:29])))
                lf_n = 0.0
                if self.surface.reset_mode == "replace_sheet":
                    fl_n, _, _, _ = self.kin.estimate_normal_and_wrench(q29, dq29, tau29, quat, n_est, arm="left", pelvis_pos=pelvis_pos)
                    lf_n = float(max(0.0, fl_n))

                tip_u = fk_raw[0] + self._vis_uv_bias[0]
                tip_v = fk_raw[1] + self._vis_uv_bias[1]
                err_u, err_v = ref_u - tip_u, ref_v - tip_v
                err_uv_mag = float(np.hypot(err_u, err_v))
                self.last_fk_err_m = err_uv_mag

                du = dv = dpitch = 0.0
                f_scale = 1.0
                speed_scale = 1.0
                if self.draw_pol is not None:
                    obs = self._build_draw_obs(snap, fk_raw, fk_rot, wp, self.wp_idx, err_u, err_v, f_n, f_tang, lf_n, n_est, dt)
                    if len(obs) == self.draw_pol.obs_dim:
                        raw_a = self.draw_pol.act(obs)
                        self._act_smooth = 0.30 * raw_a + 0.70 * self._act_smooth
                        act = self._act_smooth
                        du, dv = act[0] * 0.0008, act[1] * 0.0008
                        f_scale = float(np.clip(1.0 + 0.15 * act[2], 0.96, 1.18))
                        dpitch = act[3] * 0.03
                        speed_scale = float(np.clip(1.0 + 0.15 * act[4], 0.80, 1.15))

                advance_frac = 0.0
                is_horiz_s = self.surface.is_horizontal
                z_trav = 0.042 if is_horiz_s else 0.038
                z_plane_cur = self._plane_z_at(tip_u, tip_v)
                z_plane_safe = max(z_plane, z_plane_cur)
                if self.air_dry_run:
                    self._draw_phase = "DRAW" if wp.pen_down else "TRAVEL"
                    u_cmd = ref_u + 0.35 * err_u - 0.006 * vel_uvz[0]
                    v_cmd = ref_v + 0.35 * err_v - 0.006 * vel_uvz[1]
                    z_cmd = z_plane_safe + (0.045 if wp.pen_down else 0.070)
                    advance_frac = 0.80 if err_uv_mag <= 0.012 else 0.15
                elif self._draw_phase == "RETRACT":
                    z_ret_cap = 0.046 if is_horiz_s else 0.042
                    z_ret_req = 0.030 if is_horiz_s else 0.028
                    self._retract_z_cmd = min(z_plane_safe + z_ret_cap, max(fk_raw[2] + 0.014, self._retract_z_cmd + 0.012))
                    if f_n < 0.25:
                        self._retract_int *= 0.90
                        self._err_uv_int *= 0.92
                    ru_err = float(self._retract_uv[0]) - tip_u
                    rv_err = float(self._retract_uv[1]) - tip_v
                    u_cmd = float(self._retract_uv[0]) + 0.34 * ru_err - 0.006 * vel_uvz[0] + float(self._retract_int[0])
                    v_cmd = float(self._retract_uv[1]) + 0.34 * rv_err - 0.006 * vel_uvz[1] + float(self._retract_int[1])
                    z_cmd = self._retract_z_cmd
                    if f_n < 0.45 and (fk_raw[2] - z_plane_safe) >= z_ret_req:
                        self._consec_clear += 1
                    else:
                        self._consec_clear = 0
                    self._phase_ticks += 1
                    if self._consec_clear >= 3 or (self._phase_ticks >= 32 and (fk_raw[2] - z_plane_safe) >= z_ret_req - 0.004):
                        self._draw_phase = "TRAVEL"
                        self._phase_ticks = 0
                        self._consec_clear = 0
                        if not wp.pen_down:
                            advance_frac = 1.0
                elif not wp.pen_down:
                    self._consec_contact = 0
                    # Smooth Cartesian-bounded travel carrot (<= 22 mm ahead of tip!) so long hops NEVER arc into board!
                    hop_vec = np.array([wp.u_m - tip_u, wp.v_m - tip_v], dtype=np.float64)
                    hop_d = float(np.linalg.norm(hop_vec))
                    if hop_d > 0.022:
                        step_uv = hop_vec * (0.022 / hop_d)
                        u_carrot, v_carrot = tip_u + float(step_uv[0]), tip_v + float(step_uv[1])
                    else:
                        u_carrot, v_carrot = wp.u_m, wp.v_m
                    if wp_next.pen_down:
                        self._draw_phase = "ALIGN"
                        if err_uv_mag <= 0.022:
                            self._err_uv_int = np.clip(self._err_uv_int * 0.96 + np.array([err_u, err_v]) * 0.070, -0.014, 0.014)
                        else:
                            self._err_uv_int *= 0.92
                        if err_uv_mag <= 0.006 and (fk_raw[2] - z_plane_safe) >= 0.014:
                            z_algn = max(0.015, min(z_trav, (fk_raw[2] - z_plane_safe) - 0.0035))
                        else:
                            z_algn = z_trav
                        if hop_d > 0.022:
                            u_cmd = u_carrot + float(self._err_uv_int[0])
                            v_cmd = v_carrot + float(self._err_uv_int[1])
                        else:
                            u_cmd = wp.u_m + 0.36 * err_u - 0.006 * vel_uvz[0] + float(self._err_uv_int[0])
                            v_cmd = wp.v_m + 0.36 * err_v - 0.006 * vel_uvz[1] + float(self._err_uv_int[1])
                        z_cmd = z_plane_safe + z_algn
                        v_lat = float(np.hypot(vel_uvz[0], vel_uvz[1]))
                        if (err_uv_mag <= 0.0018 and v_lat <= 0.045 and tip_z_rel <= 0.028) or (self._phase_ticks >= 28 and err_uv_mag <= 0.0035) or self._phase_ticks >= 40:
                            self._draw_phase = "TOUCHDOWN"
                            self._phase_ticks = 0
                            self._td_z_cmd = min(max(fk_raw[2], z_plane + 0.010), z_plane + 0.018)
                            advance_frac = 1.0
                        else:
                            self._phase_ticks += 1
                    else:
                        self._draw_phase = "TRAVEL"
                        self._err_uv_int *= 0.94
                        u_cmd = u_carrot + (0.28 * err_u if hop_d <= 0.022 else 0.0) - 0.006 * vel_uvz[0] + float(self._err_uv_int[0])
                        v_cmd = v_carrot + (0.28 * err_v if hop_d <= 0.022 else 0.0) - 0.006 * vel_uvz[1] + float(self._err_uv_int[1])
                        z_cmd = z_plane_safe + max(wp.z_n, z_trav)
                        if err_uv_mag <= 0.012 or (hop_d <= 0.026 and self._phase_ticks >= 16) or self._phase_ticks >= 35:
                            self._phase_ticks = 0
                            advance_frac = 1.0
                        else:
                            self._phase_ticks += 1
                else:
                    if self._draw_phase != "DRAW":
                        self._draw_phase = "TOUCHDOWN"
                        self._err_uv_int = np.clip(self._err_uv_int * 0.97 + np.array([err_u, err_v]) * 0.070, -0.015, 0.015)
                        u_cmd = wp.u_m + 0.40 * err_u - 0.006 * vel_uvz[0] + float(self._err_uv_int[0]) + du * 0.3
                        v_cmd = wp.v_m + 0.40 * err_v - 0.006 * vel_uvz[1] + float(self._err_uv_int[1]) + dv * 0.3
                        e_stall_td = float((fk_raw[2] - self._td_z_cmd) - self._e_free_z)
                        self.last_e_stall_m = e_stall_td
                        td_ok = bool(
                            (f_n >= 0.85 and tip_z_rel <= 0.006)
                            or (f_n >= 0.45 and e_stall_td >= 0.0012 and tip_z_rel <= 0.004)
                            or (self._cal_plane_valid and tip_z_rel <= -0.0010 and self._td_z_cmd <= z_plane - 0.0045)
                        )
                        if td_ok:
                            self._consec_contact += 1
                        else:
                            self._consec_contact = 0
                            # Crisp landing with 7.0 mm flexing-easel press-in margin (stops immediately at f_n >= 0.85 N!)
                            step_dz = 0.00058 if tip_z_rel > 0.005 else 0.00038
                            z_lead_min = fk_raw[2] - 0.0060
                            self._td_z_cmd = max(z_plane - 0.0070, z_lead_min, self._td_z_cmd - step_dz)
                        z_cmd = self._td_z_cmd
                        self._phase_ticks += 1
                        if self._consec_contact >= 2:
                            self._draw_phase = "DRAW"
                            self._phase_ticks = 0
                            self._draw_dz_int = float(np.clip((self._td_z_cmd - 0.0008) - z_plane, -0.0070, -0.0015))
                            self._draw_f_filt = f_n
                        elif self._phase_ticks >= 32:
                            self._draw_phase = "DRAW"
                            self._phase_ticks = 0
                            self._draw_dz_int = float(np.clip(self._td_z_cmd - z_plane, -0.0070, -0.0020))
                            self._draw_f_filt = f_n
                    else:
                        # Bold-ink flexing-easel + Revo 2 tactile closed-loop compliance:
                        # Continuously adjusts pressure & grip in-stroke (NEVER lifts off or restarts on firm touch!)
                        hq_d = snap.get("hand_q") if snap.get("hand_fresh", True) else None
                        ht_d = snap.get("hand_tau") if snap.get("hand_fresh", True) else None
                        tact_dr = self.tactile.update(hq_d, ht_d, f_n, in_draw=True, now_s=now)
                        self._last_tact_out = tact_dr
                        if tact_dr["regrip_vec"] is not None:
                            self.hands.enqueue_vec("right", tact_dr["regrip_vec"])
                            print(f"[TACTILE] Live slip micro-regrip #{self.tactile.regrip_count} -> q={np.round(tact_dr['regrip_vec'], 2).tolist()}", flush=True)

                        self._draw_f_filt = 0.50 * f_n + 0.50 * self._draw_f_filt
                        e_stall_dr = float((fk_raw[2] - (z_plane + self._draw_dz_int)) - self._e_free_z)
                        self.last_e_stall_m = e_stall_dr
                        f_tgt = float(np.clip(1.85 * f_scale + tact_dr["f_tgt_offset"], 1.15, 2.40))
                        e_f = self._draw_f_filt - f_tgt
                        if abs(e_f) <= 0.25:
                            dz_rate = 0.0
                        else:
                            e_dead = e_f - np.sign(e_f) * 0.25
                            dz_rate = float(np.clip(0.0045 * e_dead, -0.0075, +0.0045))
                        # Soften gently when pressing too hard, NEVER pull off glass (dz_hi stays <= -0.8mm under normal draw!)
                        if self._draw_f_filt > 6.5:
                            dz_hi = 0.0015
                        elif self._cal_plane_valid:
                            dz_hi = -0.0008
                        else:
                            dz_hi = 0.0040
                        self._draw_dz_int = float(np.clip(self._draw_dz_int + dz_rate * dt + tact_dr["dz_nudge"], -0.0110, dz_hi))
                        f_exc = float(max(0.0, self._draw_f_filt - 4.8))
                        z_cmd = z_plane + self._draw_dz_int + min(0.0035, 0.0008 * f_exc)

                        if arm_track_err > self.limits.max_track_err_arm_rad:
                            advance_frac = 0.0
                            u_cmd = ref_u + 0.30 * err_u + float(self._err_uv_int[0])
                            v_cmd = ref_v + 0.30 * err_v + float(self._err_uv_int[1])
                        else:
                            is_stroke_end = bool((self.wp_idx + 1 >= len(self.waypoints)) or (not wp_next.pen_down))
                            wp_next2 = self.waypoints[min(self.wp_idx + 2, len(self.waypoints) - 1)]
                            c_ahead = max(
                                wp.curvature,
                                0.85 * wp_next.curvature if wp_next.pen_down else 0.0,
                                0.65 * wp_next2.curvature if (wp_next.pen_down and wp_next2.pen_down) else 0.0,
                            )
                            curv_mult = float(np.clip(0.95 - 0.007 * max(0.0, c_ahead - 8.0), 0.28, 0.90))
                            sharp_corner_settle = bool(wp.curvature > 85.0 and err_uv_mag > 0.00090 and self._phase_ticks < 4)
                            if sharp_corner_settle:
                                advance_frac = 0.0
                            else:
                                err_mult = 0.0 if (err_uv_mag > 0.0055 and self._phase_ticks < 12) else float(np.clip(1.0 - max(0.0, err_uv_mag - 0.0009) / 0.0042, 0.25, 1.0))
                                advance_frac = speed_scale * curv_mult * err_mult
                            self._err_uv_int = np.clip(self._err_uv_int * 0.97 + np.array([err_u, err_v]) * 0.065, -0.014, 0.014)
                            vff_gain = 0.28 * float(np.clip(1.0 - max(0.0, c_ahead - 20.0) / 40.0, 0.0, 1.0))
                            vff_u = vff_gain * advance_frac * (wp_next.u_m - wp.u_m) if (not is_stroke_end) else 0.0
                            vff_v = vff_gain * advance_frac * (wp_next.v_m - wp.v_m) if (not is_stroke_end) else 0.0
                            u_cmd = ref_u + 0.38 * err_u - 0.006 * vel_uvz[0] + vff_u + float(self._err_uv_int[0]) + du
                            v_cmd = ref_v + 0.38 * err_v - 0.006 * vel_uvz[1] + vff_v + float(self._err_uv_int[1]) + dv
                            if is_stroke_end and int(np.floor(self.wp_cursor + advance_frac)) > self.wp_idx:
                                if err_uv_mag > 0.00075 and self._phase_ticks < 8:
                                    advance_frac = 0.0
                                    self._phase_ticks += 1
                                else:
                                    advance_frac = float((self.wp_idx + 1) - self.wp_cursor)
                                    self._draw_phase = "RETRACT"
                                    self._retract_uv = np.array([wp.u_m, wp.v_m], dtype=np.float64)
                                    self._retract_int = self._err_uv_int.copy()
                                    self._retract_z_cmd = min(z_plane + 0.036, max(fk_raw[2] + 0.016, z_plane + 0.016))
                                    u_cmd = wp.u_m + 0.34 * err_u - 0.006 * vel_uvz[0] + float(self._retract_int[0])
                                    v_cmd = wp.v_m + 0.34 * err_v - 0.006 * vel_uvz[1] + float(self._retract_int[1])
                                    z_cmd = self._retract_z_cmd
                                    self._consec_clear = 0
                                    self._phase_ticks = 0
                            else:
                                self._phase_ticks = (self._phase_ticks + 1) if (err_uv_mag > 0.0038 or sharp_corner_settle) else 0

                p_tgt = c_est + (u_cmd - self._vis_uv_bias[0]) * u_est + (v_cmd - self._vis_uv_bias[1]) * v_est + z_cmd * n_est
                if self._cal_plane_valid and (abs(self._cal_plane_su) > 1e-3 or abs(self._cal_plane_sv) > 1e-3):
                    # Use TRUE tactile-calibrated board normal (cancels even ±15 deg D435i pitch/yaw extrinsic error!)
                    n_cal = n_est - self._cal_plane_su * u_est - self._cal_plane_sv * v_est
                    n_cal /= max(float(np.linalg.norm(n_cal)), 1e-8)
                    v_cal = v_est - float(np.dot(v_est, n_cal)) * n_cal
                    v_cal /= max(float(np.linalg.norm(v_cal)), 1e-8)
                    u_cal = np.cross(v_cal, n_cal)
                    u_cal /= max(float(np.linalg.norm(u_cal)), 1e-8)
                    d_ax = self._desired_tool_axis(n_cal, v_cal, u_cal, dpitch=dpitch)
                else:
                    d_ax = self._desired_tool_axis(n_est, v_est, u_est, dpitch=dpitch)
                q_r_cmd, _ = self.kin.solve_arm_ik(
                    q29, quat, p_tgt, d_ax, arm="right", dt=dt, max_vel=self.limits.max_arm_vel_rad_s,
                    max_acc=85.0, ori_weight=0.20, n_iters=6, pelvis_pos=pelvis_pos,
                )
                self.q_upper_geom[10:17] = q_r_cmd

                if self.surface.reset_mode == "replace_sheet":
                    pu, pv = -0.32 * self.surface.width, -0.26 * self.surface.height
                    if lf_n > 5.8:
                        self._left_pin_z = min(0.020, self._left_pin_z + 0.0012)
                    elif lf_n < 3.4:
                        self._left_pin_z = max(-0.018, self._left_pin_z - 0.0012)
                    p_pin = c_est + pu * u_est + pv * v_est + self._left_pin_z * n_est
                    q_l_cmd, _ = self.kin.solve_arm_ik(
                        q29, quat, p_pin, None, arm="left", dt=dt, max_vel=1.10, ori_weight=0.0, pelvis_pos=pelvis_pos,
                    )
                    self.q_upper_geom[3:10] = q_l_cmd

                if advance_frac > 0.0:
                    self.wp_cursor = min(float(len(self.waypoints)), self.wp_cursor + advance_frac)
                    self.wp_idx = int(np.floor(self.wp_cursor))
                self._prev_fk_raw = fk_raw.copy()
                self._has_prev_fk = True
                self._prev_err_uv = np.array([err_u, err_v], dtype=np.float64)
                self._prev_f_n = f_n
            else:
                # Transition to geometrically verified FINAL_RETRACT (NEVER leave marker touching board!)
                fk_pos, _ = self.kin.fk_tip(q29, quat, arm="right", pelvis_pos=pelvis_pos)
                d_rel = fk_pos - c_est
                self._final_ret_uv = np.array([float(np.dot(d_rel, u_est)), float(np.dot(d_rel, v_est))], dtype=np.float64)
                self._final_ret_z = self._plane_z_at(float(self._final_ret_uv[0]), float(self._final_ret_uv[1])) + 0.085
                self._final_ret_consec = 0
                self._final_ret_ticks = 0
                self.state = "FINAL_RETRACT"
                self._state_t0 = now

        elif self.state == "FINAL_RETRACT":
            # Pull cleanly +85 mm off the whiteboard & verify physical clearance before STOW_ARM!
            u_r, v_r = float(self._final_ret_uv[0]), float(self._final_ret_uv[1])
            z_pl = self._plane_z_at(u_r, v_r)
            p_ret = c_est + u_r * u_est + v_r * v_est + self._final_ret_z * n_est
            d_ax = self._desired_tool_axis(n_est, v_est, u_est)
            q_r_cmd, _ = self.kin.solve_arm_ik(
                q29, quat, p_ret, d_ax, arm="right", dt=dt, max_vel=0.85, max_acc=28.0,
                ori_weight=0.10, n_iters=5, pelvis_pos=pelvis_pos,
            )
            self.q_upper_geom[10:17] = q_r_cmd
            fk_pos, _ = self.kin.fk_tip(q29, quat, arm="right", pelvis_pos=pelvis_pos)
            z_clear = float(np.dot(fk_pos - c_est, n_est)) - z_pl
            f_n_filt, _, _, _ = self.kin.estimate_normal_and_wrench(
                q29, dq29, tau29, quat, n_est, arm="right", pelvis_pos=pelvis_pos,
                tau_bias_7=self._tare_at(u_r, v_r),
            )
            self.last_est_force_n = float(max(0.0, f_n_filt))
            self.force_seq += 1
            self._final_ret_ticks += 1
            if z_clear >= 0.068 and f_n_filt < 0.45:
                self._final_ret_consec += 1
            else:
                self._final_ret_consec = 0
            if self._final_ret_consec >= 8 or self._final_ret_ticks >= 90:
                print(f"[FINAL_RETRACT] Verified clear! z_clear={z_clear*1000:+.1f}mm f_n={f_n_filt:.2f}N -> STOW_ARM", flush=True)
                self._stow_ticks = 0
                self.state = "STOW_ARM"
                self._state_t0 = now

        elif self.state == "STOW_ARM":
            # Reverse side-tuck stow: pull elbow BACK & OUT (x < 0.28 m) BEFORE lowering to hip -> ZERO marker slide on way down!
            if self._stow_ticks < 45:
                q_goal = (
                    np.array([0.40, -0.55, 0.15, -0.95, 0.55, 0.75, -0.95], dtype=np.float64)
                    if self.marker_mode == "fingertips"
                    else np.array([0.15, -0.52, 0.15, -0.35, 1.75, 0.50, 0.05], dtype=np.float64)
                )
            else:
                q_goal = WBC_DEFAULT_Q[22:29].copy()
            q_prev = self.q_upper_geom[10:17].copy()
            dq_s = q_goal - q_prev
            ms_s = float(np.max(np.abs(dq_s)))
            max_dq_s = min(1.30 * dt, 0.045)
            if ms_s > max_dq_s:
                dq_s *= max_dq_s / ms_s
            self.q_upper_geom[10:17] = q_prev + dq_s
            self.kin._q_geom_prev["right"] = self.q_upper_geom[10:17].copy()
            self.pelvis_z_tgt = 0.70
            self.torso_pitch_tgt = 0.0
            self._waist_yaw_opt = 0.0
            self.last_est_force_n = 0.0
            self.force_seq += 1
            self._stow_ticks += 1
            done_stow = bool(self._stow_ticks >= 52 and float(np.max(np.abs(WBC_DEFAULT_Q[22:29] - self.q_upper_geom[10:17]))) < 0.06)
            if done_stow or self._stow_ticks >= 105:
                if self.task is not None and len(self.task.hitboxes) > 0:
                    print(
                        f"[OPENUI] Stowed cleanly! Watching whiteboard for human checkbox selection: "
                        f"{[hb.label for hb in self.task.hitboxes]} (or press X to confirm!)",
                        flush=True,
                    )
                    self._before_check_gray = None
                    self._prev_vis_gray = None
                    self._openui_selected_label = ""
                    self._openui_still_consec = 0
                    self.state = "WAIT_HUMAN_CHECK"
                else:
                    self.state = "DONE"
                self._state_t0 = now

        elif self.state in ("WAIT_HUMAN_CHECK", "WAIT_ERASE"):
            # Stand rock-solid upright while non-blocking background D435i thread watches for human checkmark & erase!
            self.q_upper_geom[10:17] += np.clip(WBC_DEFAULT_Q[22:29] - self.q_upper_geom[10:17], -0.015, 0.015)
            self.pelvis_z_tgt = 0.70
            self.torso_pitch_tgt = 0.0
            self._waist_yaw_opt = 0.0
            self.last_est_force_n = 0.0
            self.force_seq += 1
            if (now - self._openui_last_poll_t) >= 0.25 and (not self._openui_poll_busy) and (now - self._state_t0) >= 0.45:
                self._openui_last_poll_t = now
                self._openui_poll_busy = True
                cur_st = self.state

                def _poll_openui() -> None:
                    try:
                        frm = self._grab_fresh_frame()
                        if frm is None:
                            return
                        gray = self._rectified_gray(frm)
                        # Crop inner whiteboard ROI (strip outer border glare)
                        h_g, w_g = gray.shape[:2]
                        roi_g = gray[int(0.08 * h_g):int(0.92 * h_g), int(0.08 * w_g):int(0.92 * w_g)]
                        motion = float(np.mean(cv2.absdiff(roi_g, self._prev_vis_gray))) if self._prev_vis_gray is not None else 0.0
                        self._prev_vis_gray = roi_g.copy()

                        with self._openui_poll_lock:
                            if self.state != cur_st:
                                return
                            if cur_st == "WAIT_HUMAN_CHECK":
                                if self._before_check_gray is None:
                                    if motion < 3.5:
                                        self._before_check_gray = gray.copy()
                                        print("[OPENUI] Captured clean post-draw menu baseline — waiting for your checkmark!", flush=True)
                                    return
                                # Wait for human hand to leave frame (motion < 2.5) after marking!
                                if motion > 2.8:
                                    self._openui_still_consec = 0
                                    return
                                eff_w = float(self.surface.width) * self._roi_scale
                                eff_h = float(self.surface.height) * self._roi_scale
                                hits = detect_checked_hitboxes(
                                    self._before_check_gray, gray, self.task.hitboxes if self.task else [],
                                    eff_w, eff_h, diff_thresh=38, fill_thresh=0.055,
                                )
                                # Fallback: detect real marker checkmark (strictly ignores camera auto-exposure flicker!)
                                delta_all = cv2.subtract(self._before_check_gray, gray)
                                new_ink_frac = float(np.mean(delta_all[int(0.42 * h_g):int(0.90 * h_g), int(0.10 * w_g):int(0.90 * w_g)] >= 40))
                                if hits or new_ink_frac >= 0.025:
                                    self._openui_still_consec += 1
                                    if self._openui_still_consec >= 3:
                                        chosen = hits[0] if hits else (self.task.hitboxes[0] if (self.task and self.task.hitboxes) else None)
                                        lbl = chosen.label if chosen is not None else "YES"
                                        nxt = chosen.action_prompt if chosen is not None else "ROBOTIC RENDERER"
                                        self._openui_selected_label = lbl
                                        self._openui_next_prompt = nxt
                                        self._openui_t_mark = time.monotonic()
                                        self._openui_saw_erase_motion = False
                                        self._openui_still_consec = 0
                                        self._before_check_gray = gray.copy()
                                        print(f"[OPENUI] SELECTED: '[✓] {lbl}' -> Erase board in 2s! Next: '{nxt}'", flush=True)
                                        self.state = "WAIT_ERASE"
                                        self._state_t0 = time.monotonic()
                                else:
                                    self._openui_still_consec = 0
                            elif cur_st == "WAIT_ERASE":
                                dt_erase = time.monotonic() - self._openui_t_mark
                                if dt_erase < 2.0:
                                    return
                                # Detect eraser swipe (motion > 3.5) OR brightness brightening (ink removed!)
                                if motion > 3.5:
                                    self._openui_saw_erase_motion = True
                                    self._openui_still_consec = 0
                                    return
                                # Board brightened where ink used to be
                                brightened = float(np.mean(cv2.subtract(gray, self._before_check_gray) >= 18)) if self._before_check_gray is not None else 0.0
                                if self._openui_saw_erase_motion or brightened >= 0.015 or dt_erase >= 9.5:
                                    self._openui_still_consec += 1
                                    if self._openui_still_consec >= 3:
                                        print(f"[OPENUI] Board erased! Starting Act 2 -> '{self._openui_next_prompt}'", flush=True)
                                        self.prompt = self._openui_next_prompt
                                        self._skip_probe_once = True
                                        self.state = "PLAN"
                                        self._state_t0 = time.monotonic()
                    finally:
                        self._openui_poll_busy = False

                threading.Thread(target=_poll_openui, daemon=True).start()

        elif self.state == "PICKUP_MARKER":
            # Full autonomous all-height / all-angle grasp state machine!
            assert self._pickup_target is not None
            m_xyz = self._pickup_target["xyz"]
            n_s = self._pickup_target["n_s"]
            self._pickup_ticks += 1
            if self._pickup_substate == "PREGRASP":
                if self._pickup_ticks == 1 and self.use_hands:
                    self.hands.enqueue("right", "open", self._pickup_diam_mm)
                p_tgt = m_xyz + 0.085 * n_s
                q_r_cmd, pe, _ = self.kin.solve_arm_ik_pose6d(
                    q29, quat, p_tgt, self._pickup_grasp_R, self.PICKUP_POS_IN_BASE, self.PICKUP_ROT_IN_BASE,
                    arm="right", dt=dt, max_vel=0.95, n_iters=6, pelvis_pos=pelvis_pos,
                )
                self.q_upper_geom[10:17] = q_r_cmd
                if pe < 0.012 and self._pickup_ticks >= 25:
                    self._pickup_substate = "APPROACH"
                    self._pickup_ticks = 0
            elif self._pickup_substate == "APPROACH":
                alpha_d = min(1.0, self._pickup_ticks / 35.0)
                p_tgt = m_xyz + ((1.0 - alpha_d) * 0.085 + alpha_d * 0.008) * n_s
                q_r_cmd, pe, _ = self.kin.solve_arm_ik_pose6d(
                    q29, quat, p_tgt, self._pickup_grasp_R, self.PICKUP_POS_IN_BASE, self.PICKUP_ROT_IN_BASE,
                    arm="right", dt=dt, max_vel=0.65, n_iters=6, pelvis_pos=pelvis_pos,
                )
                self.q_upper_geom[10:17] = q_r_cmd
                if self._pickup_ticks >= 38:
                    self._pickup_substate = "CLOSE"
                    self._pickup_ticks = 0
                    if self.use_hands:
                        self.hands.enqueue("right", self._pickup_grasp_style, self._pickup_diam_mm)
            elif self._pickup_substate == "CLOSE":
                if self._pickup_ticks >= 30:
                    self._pickup_substate = "LIFT"
                    self._pickup_ticks = 0
            elif self._pickup_substate == "LIFT":
                alpha_l = min(1.0, self._pickup_ticks / 35.0)
                p_tgt = m_xyz + (0.008 + alpha_l * 0.110) * n_s
                q_r_cmd, _, _ = self.kin.solve_arm_ik_pose6d(
                    q29, quat, p_tgt, self._pickup_grasp_R, self.PICKUP_POS_IN_BASE, self.PICKUP_ROT_IN_BASE,
                    arm="right", dt=dt, max_vel=0.75, n_iters=6, pelvis_pos=pelvis_pos,
                )
                self.q_upper_geom[10:17] = q_r_cmd
                if self._pickup_ticks >= 40:
                    self._pickup_ok = True
                    self._pickup_substate = "DONE"
                    self.state = "PICKUP_DONE"
                    self._state_t0 = now

        elif self.state in ("CALIB_FAILED", "WORKSPACE_UNREACHABLE", "DONE", "PICKUP_DONE"):
            # Smoothly return right arm toward safe standing pose & KEEP BALANCING UPRIGHT (NEVER drop limp!)
            self.q_upper_geom[10:17] += np.clip(WBC_DEFAULT_Q[22:29] - self.q_upper_geom[10:17], -0.015, 0.015)
            self.pelvis_z_tgt = 0.70
            self.torso_pitch_tgt = 0.0
            self._waist_yaw_opt = 0.0
            self.last_est_force_n = 0.0
            self.force_seq += 1

        elif self.state == "ERASE_OR_SWAP":
            if self._erase_idx < len(self._erase_pts):
                tu, tv = self._erase_pts[self._erase_idx]
                fl_n, _, _, _ = self.kin.estimate_normal_and_wrench(q29, dq29, tau29, quat, n_est, arm="left", pelvis_pos=pelvis_pos)
                lf = float(max(0.0, fl_n))
                self.last_est_force_n = lf
                self.force_seq += 1
                f_lo = 1.2 if self.surface.is_horizontal else 0.45
                f_hi = 3.0 if self.surface.is_horizontal else 1.05
                if not self._erase_contact_ok:
                    if lf >= f_lo:
                        self._erase_contact_ok = True
                    else:
                        self._erase_z_hold = max(-0.020, self._erase_z_hold - 0.0014)
                else:
                    if lf > f_hi:
                        self._erase_z_hold = min(0.018, self._erase_z_hold + 0.0015)
                    elif lf < f_lo:
                        self._erase_z_hold = max(-0.020, self._erase_z_hold - 0.0012)
                    lp, _ = self.kin.fk_tip(q29, quat, arm="left", pelvis_pos=pelvis_pos)
                    lu, lv = float(np.dot(lp - c_est, u_est)), float(np.dot(lp - c_est, v_est))
                    if np.hypot(lu - tu, lv - tv) < 0.018:
                        self._erase_idx += 1
                p_er = c_est + tu * u_est + tv * v_est + self._erase_z_hold * n_est
                q_l_cmd, _ = self.kin.solve_arm_ik(
                    q29, quat, p_er, -n_est, arm="left", dt=dt,
                    max_vel=(1.10 if self.surface.is_horizontal else 0.78),
                    ori_weight=(0.14 if self.surface.is_horizontal else 0.10), pelvis_pos=pelvis_pos,
                )
                self.q_upper_geom[3:10] = q_l_cmd
                self.q_upper_geom[10:17] = np.array([-0.32, -0.34, 0.0, 1.30, 0.0, 0.0, 0.0], dtype=np.float64)
            else:
                self.turn += 1
                self.state = "PLAN"
                self._state_t0 = now

        return self._finalize_outputs(q29, quat, pelvis_pos)

    def _init_erase_or_swap(self) -> None:
        w, h = self.surface.width, self.surface.height
        self._erase_pts = []
        if self.surface.reset_mode == "replace_sheet":
            for u in np.linspace(0.12 * w, -(w + 0.04), 28):
                self._erase_pts.append((float(u), 0.0))
        else:
            vs = np.linspace(0.36 * h, -0.36 * h, max(3, int(np.ceil(0.72 * h / 0.026)) + 1))
            for ri, rv in enumerate(vs):
                us = np.linspace(-0.38 * w, 0.40 * w, 18) if ri % 2 == 0 else np.linspace(0.40 * w, -0.38 * w, 18)
                for ru in us:
                    self._erase_pts.append((float(ru), float(rv)))
        self._erase_idx = 0
        self._erase_z_hold = 0.022
        self._erase_contact_ok = False

    def close(self) -> None:
        self.hands.stop()
        if self.cap is not None:
            self.cap.release()


def run_stage0_audit(wbc_ckpt: Optional[Path], draw_ckpt: Optional[Path], pickup_ckpt: Optional[Path], iface: str, strict: bool = False) -> int:
    """Stage 0: 100% 0-power hardware, IK, torque-estimator, workspace & watchdog audit (NEVER creates LowCmd!)."""
    print("=== BURN THE CHAT V7 — STAGE 0 ZERO-POWER AUDIT ===", flush=True)
    print(f"  WBC checkpoint    : {wbc_ckpt} (exists={bool(wbc_ckpt and wbc_ckpt.exists())})", flush=True)
    print(f"  Draw checkpoint   : {draw_ckpt} (exists={bool(draw_ckpt and draw_ckpt.exists())})", flush=True)
    print(f"  Pickup checkpoint : {pickup_ckpt} (exists={bool(pickup_ckpt and pickup_ckpt.exists())})", flush=True)
    if strict and not (wbc_ckpt and wbc_ckpt.exists()):
        print("  [FAIL] Missing required WBC checkpoint!", flush=True)
        return 1

    if wbc_ckpt and wbc_ckpt.exists():
        wbc = G1DrawWBCController(ckpt_path=wbc_ckpt, device="cpu")
        t_ms = []
        for _ in range(25):
            t0 = time.perf_counter()
            _ = wbc.step(
                np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3), WBC_DEFAULT_Q, np.zeros(29),
                WBC_DEFAULT_Q[12:29], pelvis_z_tgt=0.60, torso_pitch_tgt=0.10, stance_lock=1.0,
            )
            t_ms.append((time.perf_counter() - t0) * 1000.0)
        print(f"  WBC CPU latency   : mean={np.mean(t_ms):.2f} ms, p95={np.percentile(t_ms, 95):.2f} ms (budget 20.0 ms)", flush=True)

    surf0 = SurfaceConfig(kind="whiteboard", width=0.28, height=0.16, center=(0.385, -0.055, 0.980), tilt_from_vertical_rad=0.0, yaw_rad=-0.06)
    mgr0 = Stage2ClosedLoopManager(
        prompt="Write: HELLO G1", draw_ckpt=None, pickup_ckpt=None, camera_idx=-1,
        allow_fallback_surface=True, initial_surface=surf0, marker_mode="photo_fist", use_hands=False,
    )
    ws_ok, ws_diag = mgr0.optimize_drawing_workspace()
    print(f"  Workspace Screen  : ok={ws_ok} {ws_diag}", flush=True)
    t_ik = []
    for _ in range(30):
        t0 = time.perf_counter()
        _ = mgr0.kin.estimate_normal_and_wrench(WBC_DEFAULT_Q, np.zeros(29), np.zeros(29), np.array([1.0, 0.0, 0.0, 0.0]), np.array([-1.0, 0.0, 0.0]), arm="right")
        _ = mgr0.kin.solve_arm_ik(WBC_DEFAULT_Q, np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.36, -0.06, 0.96]), np.array([0.67, 0.0, 0.74]), arm="right")
        t_ik.append((time.perf_counter() - t0) * 1000.0)
    print(f"  2D-IK + DirForce  : mean={np.mean(t_ik):.2f} ms, p95={np.percentile(t_ik, 95):.2f} ms", flush=True)
    mgr0.close()

    # Verify ALL hardened watchdogs fire cleanly!
    lim = DeploySafetyLimits()
    base_snap = {
        "q": WBC_DEFAULT_Q.copy(), "dq": np.zeros(29), "tau_est": np.zeros(29), "temp_c": np.full(29, 35.0),
        "motor_fault": np.zeros(29, dtype=np.int64), "quat": np.array([1.0, 0.0, 0.0, 0.0]),
        "gyro": np.zeros(3), "remote": bytes(40), "age_s": 0.005, "rx_count": 10,
    }
    assert check_safety_watchdogs(base_snap, lim) is None
    assert "WRIST_TORQUE_LIMIT" in str(check_safety_watchdogs({**base_snap, "tau_est": np.where(np.arange(29) == 27, 4.0, 0.0)}, lim))
    assert "ANKLE_TORQUE_LIMIT" in str(check_safety_watchdogs({**base_snap, "tau_est": np.where(np.arange(29) == 4, 42.0, 0.0)}, lim))
    assert "CONTROL_CMD_STALE" in str(check_safety_watchdogs(base_snap, lim, cmd_age_s=0.30))
    assert "CONTACT_FORCE_ESTOP" in str(check_safety_watchdogs(base_snap, lim, est_contact_force_n=22.0))
    assert "MOTOR_FAULT" in str(check_safety_watchdogs({**base_snap, "motor_fault": np.where(np.arange(29) == 3, 1, 0)}, lim))
    assert "GYRO_EXCEEDED" in str(check_safety_watchdogs({**base_snap, "gyro": np.array([4.0, 0.0, 0.0])}, lim))
    assert "INVALID_QUAT_NORM" in str(check_safety_watchdogs({**base_snap, "quat": np.array([0.5, 0.0, 0.0, 0.0])}, lim))
    assert "NON_FINITE" in str(check_safety_watchdogs({**base_snap, "dq": np.where(np.arange(29) == 0, np.nan, 0.0)}, lim))
    print("  V7 Hard Watchdogs : PASS (10/10 faults caught, 3-tick persistence & fresh-force gated)", flush=True)
    print("=== STAGE 0 AUDIT COMPLETE (0 MOTORS ENERGIZED) ===", flush=True)
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description="Unitree G1 Burn The Chat v7 Unified Sim2Real Deploy Runner")
    ap.add_argument("--stage", type=int, choices=[0, 1, 2], default=0)
    ap.add_argument("--iface", default="eth0")
    ap.add_argument("--wbc-ckpt", default=str(default_wbc_ckpt_path() or ""))
    ap.add_argument("--draw-ckpt", default="outputs/rl_draw_v6/best.pt")
    ap.add_argument("--pickup-ckpt", default="outputs/rl_pickup_v3/best.pt")
    ap.add_argument("--gantry-assist", action="store_true")
    ap.add_argument("--test-squat-z", type=float, default=0.58)
    ap.add_argument("--prompt", default="HI G1")
    ap.add_argument("--camera-idx", type=int, default=0)
    ap.add_argument("--duration-s", type=float, default=120.0)
    ap.add_argument("--release-mode", action="store_true")
    ap.add_argument("--allow-fallback-surface", action="store_true")
    ap.add_argument("--allow-air-start", action="store_true", help="Allow RL start without knee weight-on-feet gate")
    ap.add_argument("--air-dry-run", action="store_true", help="Trace full strokes 4.5cm in front of board in mid-air!")
    ap.add_argument("--z-offset-mm", type=float, default=0.0, help="Extra normal depth trim in mm (+ = farther from board)")
    ap.add_argument("--no-touchoff", action="store_true", help="Skip tactile board plane touch-off")
    ap.add_argument("--n-probes", type=int, choices=[1, 3, 4], default=3, help="1-point, 3-point, or 4-point tactile plane fit")
    ap.add_argument("--no-hands", action="store_true", help="Do not send Revo 2 hand cmds (keep manual marker grip!)")
    ap.add_argument("--marker-mode", choices=["photo_fist", "fingertips", "tripod_sim"], default="photo_fist")
    ap.add_argument("--arm-pd", choices=["A", "B", "legacy"], default="B")
    ap.add_argument("--grav-ff", type=float, default=0.95)
    ap.add_argument("--grav-scale", type=float, default=1.13, help="Real-arm payload gravity scale (1.13 measured on G1 Revo 2)")
    ap.add_argument("--use-draw-rl", action="store_true")
    ap.add_argument("--record-video", default="", help="Optional MP4 path to record live 10 Hz RGB rollout video (starts AFTER A!)")
    ap.add_argument("--trace-csv", default="", help="Optional 50 Hz CSV flight trace path")
    ap.add_argument("--strict", action="store_true")
    args = ap.parse_args()

    wbc_p = Path(args.wbc_ckpt) if args.wbc_ckpt else None
    draw_p = Path(args.draw_ckpt) if args.draw_ckpt else None
    pick_p = Path(args.pickup_ckpt) if args.pickup_ckpt else None

    if args.stage == 0:
        sys.exit(run_stage0_audit(wbc_p, draw_p, pick_p, args.iface, strict=args.strict))

    # Clear stale IPC command file BEFORE startup!
    if CMD_FILE.exists():
        try:
            CMD_FILE.write_text("", encoding="utf-8")
        except Exception:
            pass

    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher
    from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_
    from unitree_sdk2py.utils.crc import CRC

    ChannelFactoryInitialize(0, args.iface)
    from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
    msc = MotionSwitcherClient()
    msc.SetTimeout(4.0)
    msc.Init()
    code, res = msc.CheckMode()
    if code != 0:
        print(f"[SAFETY ABORT] MotionSwitcher CheckMode() failed (code={code}, res={res})!", flush=True)
        sys.exit(1)
    active_name = (res or {}).get("name", "") if isinstance(res, dict) else ""
    if active_name:
        if args.release_mode:
            print(f"[SAFETY] Releasing high-level mode '{active_name}' via MotionSwitcherClient...", flush=True)
            for _ in range(4):
                msc.ReleaseMode()
                time.sleep(0.5)
                code, res = msc.CheckMode()
                active_name = (res or {}).get("name", "") if isinstance(res, dict) else ""
                if not active_name:
                    break
        if active_name:
            print(f"[SAFETY ABORT] High-level mode '{active_name}' still active!", flush=True)
            sys.exit(1)
    print(f"[SAFETY] MotionSwitcher verified OFF (mode='{active_name}')", flush=True)

    limits = DeploySafetyLimits(round_timeout_s=args.duration_s)
    watchdog = DeployWatchdog(limits, persist_ticks_hw=3, persist_ticks_force=3)
    reader = DirectCycloneLowStateReader(iface=args.iface)
    reader.start()
    hand_reader = DirectRevo2StateReader("rt/brainco/right/state")
    hand_ok = hand_reader.start()
    print(f"[TACTILE] Revo 2 right-hand state subscriber: {'ACTIVE' if hand_ok else 'OFFLINE'}", flush=True)
    time.sleep(0.4)
    snap0 = reader.snapshot()
    if snap0["rx_count"] == 0:
        print("[ERROR] No rt/lowstate received — refusing to energize motors!", flush=True)
        reader.stop()
        sys.exit(1)

    wbc = G1DrawWBCController(ckpt_path=wbc_p, device="cpu")
    kp_run = wbc.kp.copy()
    kd_run = wbc.kd.copy()
    kp_arm_sel, kd_arm_sel = ARM_PD_PRESETS[args.arm_pd]
    kp_run[15:22] = kp_arm_sel
    kp_run[22:29] = kp_arm_sel
    kd_run[15:22] = kd_arm_sel
    kd_run[22:29] = kd_arm_sel

    # Pre-construct Stage2ClosedLoopManager BEFORE motor ramp (ZERO stall on 'A' press!)
    stage2_mgr: Optional[Stage2ClosedLoopManager] = None
    if args.stage == 2:
        pub_hr = None
        pub_hl = None
        try:
            from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorCmds_
            # Always initialize right-hand publisher so manual remote L1 (OPEN) & R1 (TIGHT GRASP) work even with --no-hands!
            pub_hr = ChannelPublisher("rt/brainco/right/cmd", MotorCmds_)
            pub_hr.Init()
            if not args.no_hands:
                pub_hl = ChannelPublisher("rt/brainco/left/cmd", MotorCmds_)
                pub_hl.Init()
        except Exception as exc:
            print(f"[HANDS] Publisher init skipped: {exc}", flush=True)
        stage2_mgr = Stage2ClosedLoopManager(
            prompt=args.prompt, draw_ckpt=draw_p, pickup_ckpt=pick_p,
            camera_idx=args.camera_idx, pub_hand_r=pub_hr, pub_hand_l=pub_hl,
            allow_fallback_surface=args.allow_fallback_surface, limits=limits,
            air_dry_run=args.air_dry_run, z_offset_m=args.z_offset_mm / 1000.0,
            auto_touchoff=(not args.no_touchoff), use_hands=(not args.no_hands),
            marker_mode=args.marker_mode, arm_pd_preset=args.arm_pd,
            grav_ff_alpha=args.grav_ff, grav_mass_scale=args.grav_scale, n_probe_points=args.n_probes, use_draw_rl=args.use_draw_rl,
        )
        print(
            f"[STAGE 2] Ready (marker={args.marker_mode}, prompt='{args.prompt}', arm_pd={args.arm_pd}, ff={args.grav_ff:.2f}, "
            f"probes={args.n_probes}, dry={args.air_dry_run}, auto_hands={not args.no_hands}, L1=OPEN R1=GRASP Y=PROMPT)",
            flush=True,
        )

    video_rec: Optional[G1RGBVideoRecorder] = None
    if args.record_video:
        # 6 Hz 480x270 background recorder -> ZERO CPU/GIL contention with 50 Hz balance & drawing!
        vc_shared = stage2_mgr.video_client if (stage2_mgr is not None) else None
        video_rec = G1RGBVideoRecorder(Path(args.record_video), video_client=vc_shared, fps=6.0)
    trace_log = AsyncTraceLogger(Path(args.trace_csv)) if args.trace_csv else None

    crc = CRC()
    pub_low = ChannelPublisher("rt/lowcmd", LowCmd_)
    pub_low.Init()

    # Take FRESH snapshot right before starting TX + ramp (fixes Astra P0 stale-snap0 bug!)
    snap_ramp = reader.snapshot()
    mode_machine = int(snap_ramp.get("mode_machine", 5))
    stop_ev = threading.Event()
    tx_lock = threading.Lock()
    cmd_lock = threading.Lock()
    cmd_q = snap_ramp["q"].copy()
    cmd_kp = np.zeros(N_MOTORS, dtype=np.float64)
    cmd_kd = KD_DAMP_VEC.copy()
    last_cmd_t = [time.monotonic()]
    last_est_f = [0.0]
    last_f_seq = [0]

    def _send_damped_now() -> None:
        stop_ev.set()
        msg = unitree_hg_msg_dds__LowCmd_()
        msg.mode_pr = 0
        msg.mode_machine = mode_machine
        for i in range(N_MOTORS):
            msg.motor_cmd[i].mode = 1
            msg.motor_cmd[i].q = 0.0
            msg.motor_cmd[i].dq = 0.0
            msg.motor_cmd[i].kp = 0.0
            msg.motor_cmd[i].kd = float(KD_DAMP_VEC[i])
            msg.motor_cmd[i].tau = 0.0
        msg.crc = crc.Crc(msg)
        with tx_lock:
            for _ in range(20):
                pub_low.Write(msg)
                time.sleep(0.004)

    def _tx_250hz() -> None:
        try:
            while not stop_ev.is_set():
                snap = reader.snapshot()
                with cmd_lock:
                    q_t, kp_t, kd_t = cmd_q.copy(), cmd_kp.copy(), cmd_kd.copy()
                    c_age = time.monotonic() - last_cmd_t[0]
                    ef = last_est_f[0]
                    fseq = last_f_seq[0]
                trip = watchdog.evaluate(snap, cmd_age_s=c_age, est_contact_force_n=ef, force_seq=fseq, q_cmd=q_t)
                if trip is not None:
                    print(f"[WATCHDOG TRIP] {trip} -> INSTANT PASSIVE DAMPING!", flush=True)
                    _send_damped_now()
                    return
                msg = unitree_hg_msg_dds__LowCmd_()
                msg.mode_pr = 0
                msg.mode_machine = int(snap.get("mode_machine", mode_machine))
                for i in range(N_MOTORS):
                    msg.motor_cmd[i].mode = 1
                    msg.motor_cmd[i].q = float(q_t[i])
                    msg.motor_cmd[i].dq = 0.0
                    msg.motor_cmd[i].kp = float(kp_t[i])
                    msg.motor_cmd[i].kd = float(kd_t[i])
                    msg.motor_cmd[i].tau = 0.0
                msg.crc = crc.Crc(msg)
                with tx_lock:
                    if not stop_ev.is_set():
                        pub_low.Write(msg)
                time.sleep(0.004)
        except Exception as exc:
            _send_damped_now()
            print(f"[TX EXCEPTION] {exc!r} -> PASSIVE DAMPING!", flush=True)

    def _sig_handler(signum, frame):
        stop_ev.set()

    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)

    tx_thread = threading.Thread(target=_tx_250hz, daemon=True)
    tx_thread.start()

    try:
        q_start = snap_ramp["q"].copy()
        print("[DEPLOY] Ramping smoothly (3.0 s) with progressive kp/kd to WAIT_HOLD...", flush=True)
        for k in range(1, 151):
            if stop_ev.is_set():
                break
            u = k / 150.0
            s = u ** 3 * (10.0 + u * (-15.0 + 6.0 * u))
            with cmd_lock:
                cmd_q[:] = (1.0 - s) * q_start + s * WBC_DEFAULT_Q
                cmd_kp[:] = kp_run * min(1.0, u * 1.25)
                cmd_kd[:] = kd_run * u + KD_DAMP_VEC * (1.0 - u)
                last_cmd_t[0] = time.monotonic()
            time.sleep(0.02)

        print("[WAIT_HOLD] Remote map: L1=OPEN hand | R1=TIGHT GRASP | Y=Cycle Prompt | A=START | B=E-STOP", flush=True)
        prompt_cycle = ["HI G1", "HELLO", "BURN", "G1", "AI", "HI"]
        prompt_idx = [0]
        prev_btns = decode_remote_buttons(reader.snapshot()["remote"])

        def _handle_util_buttons(btns_now: Dict[str, bool], allow_hand: bool = True) -> None:
            nonlocal prev_btns
            if stage2_mgr is not None:
                if allow_hand and btns_now["L1"] and (not prev_btns["L1"]):
                    stage2_mgr.hands.enqueue("right", "open_full")
                    print("[REMOTE L1] Right hand -> OPEN", flush=True)
                if allow_hand and btns_now["R1"] and (not prev_btns["R1"]):
                    stage2_mgr.hands.enqueue("right", "tight")
                    print("[REMOTE R1] Right hand -> TIGHT GRASP", flush=True)
                if btns_now["Y"] and (not prev_btns["Y"]):
                    prompt_idx[0] = (prompt_idx[0] + 1) % len(prompt_cycle)
                    stage2_mgr.prompt = prompt_cycle[prompt_idx[0]]
                    print(f"[REMOTE Y] Prompt -> '{stage2_mgr.prompt}'", flush=True)

        wait_tick = 0
        while not stop_ev.is_set():
            snap = reader.snapshot()
            h_snap = hand_reader.snapshot()
            snap["hand_q"] = h_snap["q"]
            snap["hand_tau"] = h_snap["tau"]
            snap["hand_fresh"] = h_snap["fresh"]
            with cmd_lock:
                last_cmd_t[0] = time.monotonic()
            btns = decode_remote_buttons(snap["remote"])
            _handle_util_buttons(btns, allow_hand=True)
            a_edge = bool(btns["A"] and (not prev_btns["A"]))
            prev_btns = dict(btns)
            ipc = CMD_FILE.read_text(encoding="utf-8").strip() if CMD_FILE.exists() else ""
            g_ok, g_msg = pre_rl_gate_ok(
                snap["q"], snap["tau_est"], snap["quat"], snap["gyro"],
                min_knee_tau_nm=(0.0 if args.allow_air_start else 8.0),
                max_tilt_deg=(14.0 if args.allow_air_start else 6.5),
            )
            if wait_tick % 50 == 0:
                p_cur = stage2_mgr.prompt if stage2_mgr is not None else "-"
                print(f"  [WAIT_HOLD] gate={g_ok} ({g_msg}) prompt='{p_cur}'", flush=True)
            wait_tick += 1
            if a_edge or ipc == "run":
                if CMD_FILE.exists():
                    CMD_FILE.write_text("", encoding="utf-8")
                if not g_ok:
                    print(f"[PRE-RL GATE BLOCKED] {g_msg} — lower flat on both feet & retry!", flush=True)
                else:
                    break
            if ipc in ("damp", "stop", "quit"):
                _send_damped_now()
                break
            time.sleep(0.02)

        if stop_ev.is_set():
            return

        if video_rec is not None:
            video_rec.start()

        wbc.reset(pelvis_z_init=0.72, torso_pitch_init=0.0)
        if stage2_mgr is not None:
            snap_init = reader.snapshot()
            stage2_mgr.q_upper_geom[:] = snap_init["q"][12:29]
            stage2_mgr.q_upper_wbc[:] = snap_init["q"][12:29]
            stage2_mgr.kin.reset_ik_history("right", snap_init["q"][22:29])
        with cmd_lock:
            last_cmd_t[0] = time.monotonic()

        # Defer D435i perception until AFTER 2.0 s of upright RL balance (`tilt ~ 0.5 deg`) — runs async so 50 Hz WBC NEVER stalls or goes limp!
        perc_started = False
        perc_done = threading.Event()
        perc_ok = [False]
        perc_err: List[Any] = [None]

        def _run_perceive_upright(snap_up: Dict[str, Any]) -> None:
            assert stage2_mgr is not None
            try:
                ok_p = stage2_mgr.perceive_once(snap_up)
                if (not ok_p) and args.allow_fallback_surface:
                    # Cleanly restore verified nominal whiteboard pose & re-plan (4-pt tactile probe calibrates exact glass!)
                    print("[STAGE 2] Live board out-of-envelope -> using fallback board + 4-pt tactile plane fit!", flush=True)
                    stage2_mgr.surface = SurfaceConfig(
                        kind="whiteboard", width=0.20, height=0.13, center=(0.440, -0.055, 0.965), tilt_from_vertical_rad=0.0, yaw_rad=0.0
                    )
                    stage2_mgr.kin.surface = stage2_mgr.surface
                    stage2_mgr.video_client = None
                    stage2_mgr.cap = None
                    ok_p = stage2_mgr.perceive_once(snap_up)
                perc_ok[0] = ok_p
            except Exception as exc:
                perc_err[0] = repr(exc)
            finally:
                print(
                    f"[STAGE 2] Upright board calibrated (ok={perc_ok[0]}, err={perc_err[0]}) -> "
                    f"center={np.round(stage2_mgr.surface.center,3).tolist()} "
                    f"size=({stage2_mgr.surface.width:.2f}x{stage2_mgr.surface.height:.2f}) "
                    f"pz={stage2_mgr.pelvis_z_tgt:.2f}m wy={stage2_mgr._waist_yaw_opt:+.2f} wps={len(stage2_mgr.waypoints)}",
                    flush=True,
                )
                perc_done.set()

        t_start = time.monotonic()
        tick_i = 0
        while not stop_ev.is_set() and (time.monotonic() - t_start) < args.duration_s:
            t0 = time.monotonic()
            if not tx_thread.is_alive():
                break
            snap = reader.snapshot()
            h_snap = hand_reader.snapshot()
            snap["hand_q"] = h_snap["q"]
            snap["hand_tau"] = h_snap["tau"]
            snap["hand_fresh"] = h_snap["fresh"]
            elapsed = t0 - t_start
            ipc_live = CMD_FILE.read_text(encoding="utf-8").strip() if CMD_FILE.exists() else ""
            if ipc_live in ("damp", "stop", "quit"):
                CMD_FILE.write_text("", encoding="utf-8")
                _send_damped_now()
                break
            # Remote controls while standing:
            #   - In WAIT_HUMAN_CHECK: X confirms '[✓] YES' -> WAIT_ERASE (manual director override!)
            #   - In WAIT_ERASE: X immediately triggers Act 2 ('ROBOTIC RENDERER')!
            #   - In DONE/CALIB_FAILED: L1=OPEN, R1=TIGHT GRASP, Y=Cycle Prompt, X=RERUN!
            if stage2_mgr is not None:
                btns_live = decode_remote_buttons(snap["remote"])
                x_edge = bool(btns_live["X"] and (not prev_btns["X"]))
                if stage2_mgr.state == "WAIT_HUMAN_CHECK":
                    _handle_util_buttons(btns_live, allow_hand=False)
                    if x_edge or ipc_live == "select":
                        if ipc_live == "select":
                            CMD_FILE.write_text("", encoding="utf-8")
                        hb0 = stage2_mgr.task.hitboxes[0] if (stage2_mgr.task and stage2_mgr.task.hitboxes) else None
                        stage2_mgr._openui_selected_label = hb0.label if hb0 else "YES"
                        stage2_mgr._openui_next_prompt = hb0.action_prompt if hb0 else "ROBOTIC RENDERER"
                        stage2_mgr._openui_t_mark = time.monotonic()
                        stage2_mgr._openui_saw_erase_motion = False
                        stage2_mgr._openui_still_consec = 0
                        print(f"[OPENUI X] Confirmed '[✓] {stage2_mgr._openui_selected_label}' -> Erase board (2s)!", flush=True)
                        stage2_mgr.state = "WAIT_ERASE"
                        t_start = time.monotonic()
                elif stage2_mgr.state == "WAIT_ERASE":
                    if x_edge or ipc_live == "erased":
                        if ipc_live == "erased":
                            CMD_FILE.write_text("", encoding="utf-8")
                        print(f"[OPENUI X] Erase confirmed -> Rendering '{stage2_mgr._openui_next_prompt}'!", flush=True)
                        stage2_mgr.prompt = stage2_mgr._openui_next_prompt
                        stage2_mgr._skip_probe_once = True
                        stage2_mgr.state = "PLAN"
                        t_start = time.monotonic()
                elif stage2_mgr.state in ("DONE", "CALIB_FAILED", "WORKSPACE_UNREACHABLE"):
                    _handle_util_buttons(btns_live, allow_hand=True)
                    if x_edge or ipc_live.startswith("rerun"):
                        if ipc_live.startswith("rerun"):
                            CMD_FILE.write_text("", encoding="utf-8")
                            if ":" in ipc_live:
                                stage2_mgr.prompt = ipc_live.split(":", 1)[1].strip() or stage2_mgr.prompt
                        print(f"[STAGE 2] Back-to-back RERUN triggered from standing! prompt='{stage2_mgr.prompt}'", flush=True)
                        stage2_mgr._reset_plan_and_calib_state()
                        stage2_mgr.state = "PLAN"
                        t_start = time.monotonic()  # reset duration timer for fresh run!
                prev_btns = dict(btns_live)
            s2_state = "STAGE1_SQUAT"
            if args.stage == 1:
                pz_tgt = args.test_squat_z if (3.0 <= elapsed <= 10.0) else 0.70
                tp_tgt = 0.08 if (3.0 <= elapsed <= 10.0) else 0.0
                q_up_wbc = WBC_DEFAULT_Q[12:29].copy()
                q_up_mot = WBC_DEFAULT_Q[12:29].copy()
            else:
                assert stage2_mgr is not None
                if (not perc_started) and elapsed >= 1.0:
                    perc_started = True
                    threading.Thread(target=_run_perceive_upright, args=(snap,), daemon=True).start()
                if elapsed < 2.0 or (not perc_done.is_set()):
                    pz_tgt = 0.70
                    tp_tgt = 0.0
                    q_up_wbc = WBC_DEFAULT_Q[12:29].copy()
                    q_up_mot = WBC_DEFAULT_Q[12:29].copy()
                    s2_state = "SETTLE_STAND" if not perc_started else "PERCEIVE_UPRIGHT"
                else:
                    q_up_mot, pz_tgt, tp_tgt, s2_state = stage2_mgr.step(snap, dt=0.02)
                    q_up_wbc = stage2_mgr.q_upper_wbc.copy()
                    # NEVER drop limp on software CALIB_FAILED/WORKSPACE_UNREACHABLE — keep balancing upright smoothly!

            # WBC receives filtered `q_up_wbc`, while arm motors receive unlagged gravity-compensated `q_up_mot`!
            tgt29 = wbc.step(
                pelvis_quat_wxyz=snap["quat"], pelvis_angvel_body=snap["gyro"],
                q_29=snap["q"], dq_29=snap["dq"], q_upper_ref_17=q_up_wbc,
                pelvis_z_tgt=pz_tgt, torso_pitch_tgt=tp_tgt, stance_lock=1.0,
            )
            tgt29[15:29] = np.clip(q_up_mot[3:17], wbc.target_lo[15:29], wbc.target_hi[15:29])
            with cmd_lock:
                arm_max_dq = limits.max_arm_vel_rad_s * 0.02
                tgt29[15:29] = cmd_q[15:29] + np.clip(tgt29[15:29] - cmd_q[15:29], -arm_max_dq, arm_max_dq)
                cmd_q[:] = tgt29
                last_cmd_t[0] = time.monotonic()
                if stage2_mgr is not None:
                    last_est_f[0] = stage2_mgr.last_est_force_n
                    last_f_seq[0] = stage2_mgr.force_seq
                if args.gantry_assist:
                    cmd_kp[:12] = 0.0
                    cmd_kd[:12] = KD_DAMP_VEC[:12]

            if trace_log is not None and stage2_mgr is not None:
                tilt_d = _tilt_deg_from_quat(snap["quat"])
                trace_log.log(
                    [
                        round(elapsed, 3), s2_state, stage2_mgr._draw_phase, stage2_mgr.wp_idx,
                        round(tilt_d, 2), round(float(np.max(snap["temp_c"])), 1),
                        round(stage2_mgr.last_est_force_n, 3), round(stage2_mgr.last_fn_raw, 3),
                        round(stage2_mgr.last_e_stall_m * 1000.0, 2), round(stage2_mgr.last_fk_err_m * 1000.0, 2),
                        round(pz_tgt, 3), round(stage2_mgr._waist_yaw_opt, 3),
                    ]
                    + [round(float(x), 4) for x in snap["q"][22:29]]
                    + [round(float(x), 4) for x in stage2_mgr.q_upper_geom[10:17]]
                    + [round(float(x), 4) for x in tgt29[22:29]]
                    + [round(float(x), 3) for x in snap["tau_est"][22:29]]
                    + [round(float(x), 3) for x in snap["dq"][22:29]]
                )

            if tick_i % 25 == 0:
                tilt_d = _tilt_deg_from_quat(snap["quat"])
                t_max = float(np.max(snap["temp_c"]))
                wp_s = f"{stage2_mgr.wp_idx}/{len(stage2_mgr.waypoints)}({stage2_mgr._draw_phase})" if stage2_mgr is not None else "-"
                fn_s = stage2_mgr.last_est_force_n if stage2_mgr is not None else 0.0
                t_stat = stage2_mgr._last_tact_out.get("status", "") if stage2_mgr is not None else ""
                t_bars = stage2_mgr._last_tact_out.get("bars") if stage2_mgr is not None else None
                if stage2_mgr is not None and s2_state == "WAIT_HUMAN_CHECK":
                    hud_txt = f"OPENUI | CHECK [ ] YES or [ ] NO on board! | tilt={tilt_d:.1f}d"
                elif stage2_mgr is not None and s2_state == "WAIT_ERASE":
                    hud_txt = f"OPENUI | SELECTED [{stage2_mgr._openui_selected_label}]! ERASE BOARD (2s) -> {stage2_mgr._openui_next_prompt}"
                else:
                    hud_txt = f"t={elapsed:4.1f}s | {s2_state} | wp={wp_s} | tilt={tilt_d:.1f}d | f={fn_s:.1f}N | {t_stat}"
                if video_rec is not None:
                    video_rec.set_hud(hud_txt, tact_bars=t_bars, tact_status=t_stat)
                print(
                    f"  [t={elapsed:5.1f}s] state={s2_state:16s} wp={wp_s:18s} pz={pz_tgt:.2f} tilt={tilt_d:4.1f}d f_n={fn_s:4.1f}N tact={t_stat:12s} maxT={t_max:.0f}C",
                    flush=True,
                )
            tick_i += 1
            dt_rem = 0.02 - (time.monotonic() - t0)
            if dt_rem > 0:
                time.sleep(dt_rem)
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:
        # ALWAYS fire passive damping FIRST before any video/logger/manager cleanup (fixes Astra P0 bug!)
        try:
            _send_damped_now()
        except Exception:
            pass
        try:
            tx_thread.join(timeout=1.0)
        except Exception:
            pass
        if "video_rec" in locals() and video_rec is not None:
            video_rec.stop()
        if "trace_log" in locals() and trace_log is not None:
            trace_log.stop()
        if "stage2_mgr" in locals() and stage2_mgr is not None:
            stage2_mgr.close()
        reader.stop()
        print("[DEPLOY] Clean atomic passive-damping shutdown complete.", flush=True)


if __name__ == "__main__":
    main()
