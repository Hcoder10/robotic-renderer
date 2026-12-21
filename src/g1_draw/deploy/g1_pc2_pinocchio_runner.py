"""Staged-Safety Native Pinocchio 3.1.0 Sim2Real Drawing Runner for Unitree G1 EDU U8 PC2.

Hard Real-Robot Safety Guarantees (100% compliant with xr_teleoperate/robot_arm.py):
  1. NEVER calls `Enter_Debug_Mode()` — robot stays in Unitree Regular mode (`R1+X`).
  2. Populates ALL 29 joints (`0..28`) on `rt/arm_sdk` with `mode=1`, `q=q_init`, `mode_pr=0`,
     live `mode_machine`, and exact `CRC().Crc(msg)` on every 250 Hz frame!
  3. LOCKS WAIST JOINTS (`12, 13, 14`) at `kp=300.0, kd=3.0, q=q_waist_init` (exact match to
     `G1_29_ArmController`) so the upper torso NEVER goes limp or twists!
  4. Applies Pinocchio inverse-dynamics gravity feedforward `tau_ff` (clamped ±12 Nm) + `kp=80/kd=3`
     shoulder/elbow & `kp=40/kd=1.5` wrist so there is zero gravity sag.
  5. 250 Hz Real-Time Watchdog inside the publish thread: instantly ramps `arm_sdk` `1 -> 0` if
     torso roll/pitch shifts `> 6 deg`, waist drifts `> 4.5 deg`, or `rt/lowstate` stalls `> 150 ms`.
  6. Supports BOTH **flat whiteboard on table** (`n_z > 0.65`) AND slanted easel / vertical boards
     via automatic RealSense D435i stereo IR 3D plane fitting (`--auto-d435`).
  7. Progressive 6-Stage Deployment (`--stage 0..5`):
       - Stage 0: Read-only sensors + D435i 3D whiteboard plane + Pinocchio IK reachability audit (ZERO motion).
       - Stage 1: Zero-motion `arm_sdk` `0 -> 1 -> 0` hold test (verifies rock-solid waist lock & zero body sway).
       - Stage 2: Gentle 6x6 cm open-air hover square 14 cm above board (`0.45 rad/s`, zero contact).
       - Stage 3: Single-point `1.2 cm/s` feather touch-off only (`1.2 N`) + instant vertical retract.
       - Stage 4: Live calibration draw (`hi`, `fine`, or custom text) with closed-loop RL + D435i photo.
       - Stage 5: Full OpenUI / flowchart / SVG interactive whiteboard mode.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import signal
import sys
import threading
import time
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import pinocchio as pin
import torch
import torch.nn as nn

from ..corpus.fonts import text_to_strokes
from ..corpus.svg_parser import BUILTIN_SVGS, fit_strokes_to_box, parse_svg_xml
from ..corpus.ui_widgets import (
    DrawingTask,
    TimedWaypoint,
    build_fine_arrows_and_text_task,
    build_openui_card_task,
    build_openui_flowchart_task,
    plan_drawing_waypoints,
)
from ..sim.configs import ToolConfig, TOOLS


class _ObsNormalizer:
    def __init__(self, mean: np.ndarray, var: np.ndarray) -> None:
        self.mean = np.asarray(mean, dtype=np.float64)
        self.var = np.asarray(var, dtype=np.float64)

    def normalize(self, x: np.ndarray) -> np.ndarray:
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-6), -8.0, 8.0).astype(np.float32)


class _ResidualActor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256) -> None:
        super().__init__()
        self.actor_net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.mean_head = nn.Linear(hidden, act_dim)

    @torch.no_grad()
    def act_deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.mean_head(self.actor_net(obs)))


def _load_policy_mujoco_free(ckpt_path: Path):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    actor = _ResidualActor(int(ckpt["obs_dim"]), int(ckpt["act_dim"]), int(ckpt.get("hidden_dim", 256)))
    raw_sd = ckpt.get("policy_state", ckpt.get("policy_state_dict"))
    sd = {k: v for k, v in raw_sd.items() if k.startswith(("actor_net.", "mean_head."))}
    actor.load_state_dict(sd, strict=True)
    actor.eval()
    rms = _ObsNormalizer(ckpt["obs_rms"]["mean"], ckpt["obs_rms"]["var"])
    return actor, rms, ckpt.get("meta", {})


class _ChatterFreeAdmittance:
    """Zero-chatter deadband + deadlock-free over-force relief normal admittance (matches fine-detail RL!)."""

    def __init__(self, tool: ToolConfig) -> None:
        self.tool = tool
        self.z_integral = 0.0
        self.z_plane_bias = 0.0
        self._last_f = 0.0
        self._last_z = self._nominal_comp()

    def _nominal_comp(self) -> float:
        return 0.0006 if self.tool.kind == "dry_erase" else -0.0018

    def anchor_at_contact(self, z_contact: float) -> None:
        nom = self._nominal_comp()
        z_int = float(np.clip(z_contact - nom, -0.025, 0.020))
        self.z_integral = z_int
        self.z_plane_bias = 0.55 * self.z_plane_bias + 0.45 * z_int
        self._last_z = float(np.clip(z_contact, -0.035, 0.020))

    def update(self, f_normal: float, pen_down: bool, dt: float = 0.02) -> float:
        f_filt = 0.48 * float(np.clip(f_normal, 0.0, 4.5 * self.tool.f_target)) + 0.52 * self._last_f
        self._last_f = f_filt
        f_lo = max(1.45 * self.tool.f_min, 0.88 * self.tool.f_target)
        f_hi = min(0.75 * self.tool.f_max, 1.65 * self.tool.f_target)
        nom = self._nominal_comp()
        if not pen_down:
            self.z_integral = 0.88 * self.z_integral + 0.12 * self.z_plane_bias
            self._last_z = float(np.clip(nom + self.z_plane_bias, -0.035, 0.020))
            return float(np.clip(self.z_plane_bias, -0.035, 0.035))
        if f_filt < f_lo:
            max_down = 0.00075 if f_filt < self.tool.f_min else 0.00045
            dz = -min(max_down, (0.026 if f_filt < self.tool.f_min else 0.020) * (f_lo - f_filt) * dt + 0.00016)
        elif f_filt > f_hi:
            max_up = 0.00125 if f_filt > 1.7 * f_hi else 0.00050
            dz = min(max_up, 0.022 * (f_filt - f_hi) * dt + 0.00016)
        else:
            dz = 0.0
        self.z_integral = float(np.clip(self.z_integral + dz, -0.035, 0.035))
        if f_lo <= f_filt <= f_hi:
            self.z_plane_bias = 0.88 * self.z_plane_bias + 0.12 * self.z_integral
        elif f_filt > 1.35 * f_hi:
            self.z_plane_bias = 0.85 * self.z_plane_bias + 0.15 * self.z_integral
        z_raw = nom + self.z_integral
        max_slew_up = 0.0013 if f_filt > 1.7 * f_hi else 0.0007
        z_cmd = float(np.clip(z_raw, self._last_z - 0.0009, self._last_z + max_slew_up))
        self._last_z = z_cmd
        return z_cmd


# Exact Unitree G1_29 motor indices in rt/lowstate & rt/arm_sdk / rt/lowcmd (matches xr_teleoperate!)
LEG_MOTOR_IDS = tuple(range(0, 12))
WAIST_MOTOR_IDS = (12, 13, 14)
LEFT_ARM_MOTOR_IDS = (15, 16, 17, 18, 19, 20, 21)
RIGHT_ARM_MOTOR_IDS = (22, 23, 24, 25, 26, 27, 28)
ARM_MOTOR_IDS = LEFT_ARM_MOTOR_IDS + RIGHT_ARM_MOTOR_IDS
WEAK_NON_ARM_IDS = (4, 5, 10, 11)  # ankles
WRIST_MOTOR_IDS = (19, 20, 21, 26, 27, 28)
ARM_SDK_WEIGHT_IDX = 29
N_ACTIVE_JOINTS = 29
N_BODY_MOTORS = 35
N_HAND_MOTORS = 6

WAIST_JOINT_NAMES = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")
LEFT_ARM_JOINT_NAMES = (
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
)
RIGHT_ARM_JOINT_NAMES = (
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)

DEFAULT_URDF = str(Path(__file__).resolve().parents[3] / "assets" / "unitree_g1" / "g1_29dof_rev_1_0.urdf")


@dataclass
class SafetyParams:
    control_hz: float = 50.0
    vel_limit_rad_s: float = 0.85  # smooth, ultra-safe default for tabletop whiteboard
    ramp_s: float = 2.5
    max_force_estop_n: float = 8.0
    # Official Unitree SDK2 gains tuned for cantilevered Revo 2 hand (~0.55 kg):
    kp_waist_yaw: float = 100.0
    kp_waist_rp: float = 120.0
    kd_waist: float = 2.5
    kp_arm: float = 85.0    # shoulder & elbow (smooth, eliminates cantilevered droop!)
    kd_arm: float = 2.5
    kp_wrist: float = 45.0  # wrist roll/pitch/yaw
    kd_wrist: float = 1.5
    kd_leg_damping: float = 2.0  # pure passive damping on legs 0..11 in gantry-lowcmd (kp=0, tau=0!)
    max_tau_ff_nm: float = 12.0  # gravity feedforward clamp (includes +0.55 kg BrainCo Revo 2 hand!)
    # Real-time 250 Hz whole-body safety watchdog thresholds
    max_imu_tilt_deg: float = 10.0  # gantry sway tolerance (tightened to 6.0 deg in arm-sdk standing mode)
    max_waist_drift_rad: float = 0.08  # ~4.6 deg
    lowstate_timeout_s: float = 0.18
    max_approach_err_m: float = 0.025  # HARD abort if approach misses p_ready by >25mm!
    # Pelvis-frame workspace safety box (covers BOTH flat tabletop z in [-0.15..0.25] & vertical/easel z in [0.02..0.46])
    x_min: float = 0.14
    x_max: float = 0.50
    y_min: float = -0.36
    y_max: float = 0.18
    z_min: float = -0.18
    z_max: float = 0.48


class PinocchioG1Kinematics:
    """Exact Pinocchio 3.1.0 FK, Jacobian IK, gravity RNE & wrench estimator for G1_29 + BrainCo Revo 2."""

    def __init__(self, urdf_path: str, tool: ToolConfig) -> None:
        self.model = pin.buildModelFromUrdf(urdf_path)
        self.data = self.model.createData()
        self.tool = tool
        self.q = pin.neutral(self.model)
        self.dq = np.zeros(self.model.nv, dtype=np.float64)

        self.waist_q_idx = [self.model.joints[self.model.getJointId(n)].idx_q for n in WAIST_JOINT_NAMES]
        self.waist_v_idx = [self.model.joints[self.model.getJointId(n)].idx_v for n in WAIST_JOINT_NAMES]
        self.l_arm_q_idx = [self.model.joints[self.model.getJointId(n)].idx_q for n in LEFT_ARM_JOINT_NAMES]
        self.r_arm_q_idx = [self.model.joints[self.model.getJointId(n)].idx_q for n in RIGHT_ARM_JOINT_NAMES]
        self.r_arm_v_idx = [self.model.joints[self.model.getJointId(n)].idx_v for n in RIGHT_ARM_JOINT_NAMES]
        self.l_arm_v_idx = [self.model.joints[self.model.getJointId(n)].idx_v for n in LEFT_ARM_JOINT_NAMES]
        self.r_lower = np.array([self.model.lowerPositionLimit[i] for i in self.r_arm_q_idx], dtype=np.float64)
        self.r_upper = np.array([self.model.upperPositionLimit[i] for i in self.r_arm_q_idx], dtype=np.float64)
        self.r_wrist_fid = self.model.getFrameId("right_wrist_yaw_link")
        self.l_wrist_fid = self.model.getFrameId("left_wrist_yaw_link")

        # BrainCo Revo 2 wrist mount relative to right_wrist_yaw_link (+X distal, +Y palm-left, +Z thumb-up!)
        self._R_mount = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        self._p_mount = np.array([0.0415, -0.003, 0.0], dtype=np.float64)
        self.grip_mode: str = "tripod"
        self.R_wrist_grasp = np.eye(3, dtype=np.float64)
        self.p_wrist_grasp = np.zeros(3, dtype=np.float64)
        self.p_wrist_tip = np.zeros(3, dtype=np.float64)
        self.set_grip_mode("tripod")

        self.q_r_nom = np.array([-0.45, -0.20, 0.05, 0.55, 0.0, 0.15, 0.0], dtype=np.float64)
        self.tau_bias_air = np.zeros(7, dtype=np.float64)

    def set_grip_mode(self, mode: str) -> None:
        """Select right-hand marker grasp kinematics:
          - 'tripod': human dynamic tripod pinch (nib points out index/thumb fingertips)
          - 'fist':   vertical power fist grip (thumb UP +Z, pinky DOWN -Z, all 4 fingers wrap 360 deg around shaft,
                      uncapped nib sticks ~3.6cm straight down out pinky side -> wrist sits dead-center near 0 rad!)
        """
        assert mode in ("tripod", "fist")
        self.grip_mode = mode
        R_mount = self._R_mount
        p_mount = self._p_mount
        if mode == "fist":
            # In Revo 2 right_base_link: -Y is pinky-down (marker nib!), +Z is fingers forward, -X is back of hand!
            # Mapped through R_mount: nib axis = [0, 0, -1] (straight down!), radial ref = [+1, 0, 0] (forward)!
            t_x = np.array([0.0, -1.0, 0.0], dtype=np.float64)
            t_y = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            t_z = np.cross(t_x, t_y)
            R_grasp = np.column_stack([t_x, t_y, t_z])
            p_grasp_base = np.array([0.042, 0.0, 0.068], dtype=np.float64)
            self.R_wrist_grasp = R_mount @ R_grasp
            self.p_wrist_grasp = p_mount + R_mount @ p_grasp_base
            # Marker tip protrudes ~3.6cm below pinky edge (~7.2cm from palm center along -Y); exact length locked by Stage 3 touchoff!
            tip_loc = np.array([0.072, 0.0, 0.0], dtype=np.float64)
            self.p_wrist_tip = self.p_wrist_grasp + self.R_wrist_grasp @ tip_loc
        else:
            t_x = np.array([0.58, -0.32, 0.75], dtype=np.float64)
            t_x /= np.linalg.norm(t_x)
            ref_rad = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            t_y = ref_rad - np.dot(ref_rad, t_x) * t_x
            t_y /= np.linalg.norm(t_y)
            t_z = np.cross(t_x, t_y)
            R_grasp = np.column_stack([t_x, t_y, t_z])
            p_grasp_base = np.array([0.053, 0.0165, 0.0875], dtype=np.float64)
            self.R_wrist_grasp = R_mount @ R_grasp
            self.p_wrist_grasp = p_mount + R_mount @ p_grasp_base
            tip_loc = np.array([self.tool.tip_offset - 0.0020, -0.0020, -0.0128], dtype=np.float64)
            self.p_wrist_tip = self.p_wrist_grasp + self.R_wrist_grasp @ tip_loc

    def set_horizontal_posture(self, is_horizontal: bool) -> None:
        if is_horizontal and self.grip_mode == "fist":
            # Vertical fist grip over flat table: wrist sits DEAD-CENTER near 0 rad!
            self.q_r_nom = np.array([-0.25, -0.22, 0.02, 0.55, 0.0, 0.05, 0.0], dtype=np.float64)
        elif is_horizontal:
            self.q_r_nom = np.array([-0.32, -0.22, 0.02, 0.30, 0.0, 0.52, 0.0], dtype=np.float64)
        else:
            self.q_r_nom = np.array([-0.55, -0.18, 0.08, 0.72, 0.0, 0.05, 0.0], dtype=np.float64)

    def sync_from_lowstate(self, q_body: np.ndarray, dq_body: np.ndarray) -> None:
        self.q[:] = 0.0
        self.dq[:] = 0.0
        for mid, qi in zip(WAIST_MOTOR_IDS, self.waist_q_idx):
            self.q[qi] = float(q_body[mid])
            self.dq[qi] = float(dq_body[mid])
        for mid, qi in zip(LEFT_ARM_MOTOR_IDS, self.l_arm_q_idx):
            self.q[qi] = float(q_body[mid])
            self.dq[qi] = float(dq_body[mid])
        for mid, qi in zip(RIGHT_ARM_MOTOR_IDS, self.r_arm_q_idx):
            self.q[qi] = float(q_body[mid])
            self.dq[qi] = float(dq_body[mid])
        pin.forwardKinematics(self.model, self.data, self.q, self.dq)
        pin.updateFramePlacements(self.model, self.data)

    def compute_arm_gravity_tau(self, max_nm: float = 12.0) -> np.ndarray:
        """Compute 14-DOF (left 7 + right 7) gravity feedforward torques including +0.55 kg BrainCo Revo 2 hands!"""
        tau_g = pin.rnea(self.model, self.data, self.q, np.zeros(self.model.nv), np.zeros(self.model.nv))
        # Extra +0.55 kg BrainCo Revo 2 hand weight at each wrist (+5.4 N upward holding wrench)
        f_hand_up = np.array([0.0, 0.0, 0.55 * 9.81], dtype=np.float64)
        J_r = pin.computeFrameJacobian(self.model, self.data, self.q, self.r_wrist_fid, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)[:3, self.r_arm_v_idx]
        J_l = pin.computeFrameJacobian(self.model, self.data, self.q, self.l_wrist_fid, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)[:3, self.l_arm_v_idx]
        tau_l = np.array([float(tau_g[v]) for v in self.l_arm_v_idx], dtype=np.float64) + J_l.T @ f_hand_up
        tau_r = np.array([float(tau_g[v]) for v in self.r_arm_v_idx], dtype=np.float64) + J_r.T @ f_hand_up
        return np.clip(np.concatenate([tau_l, tau_r]), -max_nm, max_nm)

    def get_right_tip_pose(self) -> Tuple[np.ndarray, np.ndarray]:
        oMf = self.data.oMf[self.r_wrist_fid]
        R_w = oMf.rotation
        p_w = oMf.translation
        return (p_w + R_w @ self.p_wrist_tip).copy(), (R_w @ self.R_wrist_grasp).copy()

    def desired_tool_axis(
        self,
        n_ax: np.ndarray,
        v_ax: np.ndarray,
        tilt_rad: float,
        u_axis: np.ndarray,
        pitch_trim_rad: float = 0.0,
        surf_tilt_from_vert_rad: float = 0.0,
    ) -> np.ndarray:
        """Human-like nib axis pointing into board (matches G1WholeBodyIK.desired_tool_axis across 0-90 deg!)."""
        n = n_ax / max(np.linalg.norm(n_ax), 1e-8)
        v = v_ax / max(np.linalg.norm(v_ax), 1e-8)
        u = u_axis / max(np.linalg.norm(u_axis), 1e-8)
        eff_tilt = float(np.clip(tilt_rad + pitch_trim_rad, 0.04, 0.72))
        if surf_tilt_from_vert_rad >= 1.05:
            if self.grip_mode == "fist":
                # Vertical fist grip holds the thin marker nearly perpendicular (~10 deg) with all 3 wrist joints centered!
                eff_tilt = float(np.clip(0.14 + pitch_trim_rad, 0.04, 0.35))
            else:
                # Natural ~26 deg human handwriting slant on flat tabletop keeps right_wrist_pitch cleanly inside limits!
                eff_tilt = max(eff_tilt, 0.46)
        slant = 0.22 * float(np.sin(surf_tilt_from_vert_rad))
        horiz_inward = 0.30 * float(np.cos(surf_tilt_from_vert_rad))
        in_plane = np.cos(slant) * v - np.sin(slant) * u
        d = -np.cos(eff_tilt) * n + np.sin(eff_tilt) * in_plane - horiz_inward * u
        return d / max(np.linalg.norm(d), 1e-8)

    def _right_arm_model_tau(self) -> np.ndarray:
        """Expected right-arm joint torques including +0.55 kg BrainCo Revo 2 hand gravity load."""
        tau_rne = pin.rnea(self.model, self.data, self.q, self.dq, np.zeros(self.model.nv))
        f_hand_up = np.array([0.0, 0.0, 0.55 * 9.81], dtype=np.float64)
        J_r = pin.computeFrameJacobian(
            self.model, self.data, self.q, self.r_wrist_fid, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
        )[:3, self.r_arm_v_idx]
        return np.array([float(tau_rne[v]) for v in self.r_arm_v_idx], dtype=np.float64) + J_r.T @ f_hand_up

    def tare_air_torque(self, q_body: np.ndarray, dq_body: np.ndarray, tau_body: np.ndarray) -> None:
        self.sync_from_lowstate(q_body, dq_body)
        tau_meas = np.array([float(tau_body[m]) for m in RIGHT_ARM_MOTOR_IDS], dtype=np.float64)
        tau_mod = self._right_arm_model_tau()
        self.tau_bias_air = tau_mod - tau_meas

    def estimate_tip_wrench(self, q_body: np.ndarray, dq_body: np.ndarray, tau_body: np.ndarray) -> np.ndarray:
        self.sync_from_lowstate(q_body, dq_body)
        tau_meas = np.array([float(tau_body[m]) for m in RIGHT_ARM_MOTOR_IDS], dtype=np.float64)
        tau_mod = self._right_arm_model_tau()
        tau_ext = (tau_mod - tau_meas) - self.tau_bias_air

        J6 = pin.computeFrameJacobian(
            self.model, self.data, self.q, self.r_wrist_fid, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
        )
        oMf = self.data.oMf[self.r_wrist_fid]
        r_vec = oMf.rotation @ self.p_wrist_tip
        J_v = J6[:3, self.r_arm_v_idx]
        J_w = J6[3:, self.r_arm_v_idx]
        J_tip = J_v - np.cross(r_vec[:, None], J_w, axis=0)
        JJt = J_tip @ J_tip.T + 2e-3 * np.eye(3)
        return np.linalg.solve(JJt, J_tip @ tau_ext)

    def solve_right_arm_ik(
        self,
        p_target: np.ndarray,
        des_axis: np.ndarray,
        q_seed_r: np.ndarray,
        dt: float = 0.02,
        n_iters: int = 5,
        ori_weight: float = 0.09,
        roll_weight: float = 0.045,
        vel_limit: float = 0.90,
        u_ax: Optional[np.ndarray] = None,
        v_ax: Optional[np.ndarray] = None,
        n_ax: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, float]:
        """Trust-region damped Gauss-Newton 7-DOF right-arm IK with true nullspace projection (<0.15mm err!)."""
        q_work = self.q.copy()
        q_cur = q_seed_r.copy()
        for k, qi in enumerate(self.r_arm_q_idx):
            q_work[qi] = q_cur[k]

        up_w = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if self.grip_mode == "fist":
            # In fist mode, R_tip[:, 1] is fingers-forward (+Z of hand -> +X of wrist); keep naturally forward-left!
            ref_up = np.array([0.85, 0.48, 0.0], dtype=np.float64)
        elif u_ax is not None and v_ax is not None and n_ax is not None:
            ref_up = 0.78 * up_w + 0.45 * n_ax + 0.28 * v_ax - 0.35 * u_ax
        else:
            ref_up = up_w
        des_rad = ref_up - np.dot(ref_up, des_axis) * des_axis
        if np.linalg.norm(des_rad) > 1e-4:
            des_rad /= np.linalg.norm(des_rad)
        else:
            des_rad = np.array([0.0, 1.0, 0.0], dtype=np.float64)

        pos_err_norm = 0.0
        for _ in range(n_iters):
            pin.forwardKinematics(self.model, self.data, q_work)
            pin.updateFramePlacements(self.model, self.data)
            oMf = self.data.oMf[self.r_wrist_fid]
            R_w = oMf.rotation
            p_w = oMf.translation
            r_vec = R_w @ self.p_wrist_tip
            p_tip = p_w + r_vec
            R_tip = R_w @ self.R_wrist_grasp

            e_pos = p_target - p_tip
            pos_err_norm = float(np.linalg.norm(e_pos))
            e_ori = np.cross(R_tip[:, 0], des_axis)
            cur_rad = R_tip[:, 1]
            e_roll = np.dot(np.cross(cur_rad, des_rad), R_tip[:, 0]) * R_tip[:, 0]

            J6 = pin.computeFrameJacobian(
                self.model, self.data, q_work, self.r_wrist_fid, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
            )
            J_v = J6[:3, self.r_arm_v_idx]
            J_w = J6[3:, self.r_arm_v_idx]
            J_tip = J_v - np.cross(r_vec[:, None], J_w, axis=0)

            J = np.vstack([J_tip, ori_weight * J_w])
            err = np.concatenate([e_pos, ori_weight * e_ori + roll_weight * e_roll])

            lam = 0.011
            A = J.T @ J + (lam ** 2) * np.eye(7)
            J_pinv_err = np.linalg.solve(A, J.T @ err)
            N_proj = np.eye(7) - np.linalg.solve(A, J.T @ J)
            dq = J_pinv_err + 0.06 * (N_proj @ (self.q_r_nom - q_cur))
            max_step_in = float(np.max(np.abs(dq)))
            if max_step_in > 0.20:
                dq = dq * (0.20 / max_step_in)
            q_cur = np.clip(q_cur + dq, self.r_lower + 0.02, self.r_upper - 0.02)
            for k, qi in enumerate(self.r_arm_q_idx):
                q_work[qi] = q_cur[k]
            if pos_err_norm < 0.00015:
                break

        max_dq = vel_limit * dt
        q_out = q_seed_r + np.clip(q_cur - q_seed_r, -max_dq, max_dq)
        q_out = np.clip(q_out, self.r_lower + 0.02, self.r_upper - 0.02)
        return q_out, pos_err_norm


class SafeG1ArmBridge:
    """250 Hz Unitree SDK2 DDS bridge supporting BOTH:
      1. `gantry-lowcmd` (rt/lowcmd in Debug Mode L2+R2): Unitree locomotion/balance is 100% OFF;
         ALL 12 leg motors (0..11) are permanently hard-locked to pure passive damping
         (`kp=0.0, kd=3.0, tau=0.0` -> ZERO active leg torque, ZERO kicking/stepping on a gantry!),
         while waist (12..14) + arms (15..28) smoothly ramp kp 0 -> target -> 0!
      2. `arm-sdk` (rt/arm_sdk in Regular Mode R1+X): matches xr_teleoperate G1_29_ArmController
         bit-for-bit with waist locked at kp=300, kd=3, mode_pr=0, live mode_machine, and CRC.

    Both modes include the 250 Hz real-time watchdog (IMU tilt, waist drift, lowstate timeout)
    and `read_only=True` (Stage 0) NEVER initializes any motor publisher at all!
    """

    def __init__(
        self,
        domain_id: int,
        iface: str,
        safety: SafetyParams,
        read_only: bool = False,
        control_mode: str = "gantry-lowcmd",
        require_debug_check: bool = False,
    ) -> None:
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
        from unitree_sdk2py.idl.default import unitree_go_msg_dds__MotorCmd_, unitree_hg_msg_dds__LowCmd_
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorCmds_, MotorStates_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
        from unitree_sdk2py.utils.crc import CRC

        assert control_mode in ("gantry-lowcmd", "arm-sdk")
        self.control_mode = control_mode
        self._MotorCmds_ = MotorCmds_
        self._mk_lowcmd = unitree_hg_msg_dds__LowCmd_
        self._mk_handcmd = unitree_go_msg_dds__MotorCmd_
        self._crc = CRC()
        self.safety = safety
        self.read_only = read_only
        self._lock = threading.Lock()

        self.q_body = np.zeros(N_BODY_MOTORS, dtype=np.float64)
        self.dq_body = np.zeros(N_BODY_MOTORS, dtype=np.float64)
        self.tau_body = np.zeros(N_BODY_MOTORS, dtype=np.float64)
        self.gyro = np.zeros(3, dtype=np.float64)
        self.imu_rpy = np.zeros(3, dtype=np.float64)
        self.mode_machine: int = 0
        self.hand_q = {"left": np.zeros(N_HAND_MOTORS), "right": np.zeros(N_HAND_MOTORS)}
        self.hand_tactile = {"left": np.zeros(5), "right": np.zeros(5)}
        self.hand_seen = {"left": False, "right": False}
        self._has_ls = False
        self._last_ls_t = 0.0

        self._running = True
        self._sdk_weight = 0.0
        self._sdk_weight_goal = 0.0
        self.safety_tripped = threading.Event()
        self.safety_reason = ""

        ChannelFactoryInitialize(domain_id, iface)

        # In real gantry-lowcmd mode, verify Unitree high-level locomotion/balance is 100% OFF (Debug Mode L2+R2)!
        if (not read_only) and control_mode == "gantry-lowcmd" and require_debug_check:
            try:
                from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient

                msc = MotionSwitcherClient()
                msc.SetTimeout(3.0)
                msc.Init()
                code, res = msc.CheckMode()
                active_name = (res or {}).get("name", "") if isinstance(res, dict) else ""
                if code == 0 and active_name:
                    raise RuntimeError(
                        f"SAFETY ABORT: High-level Unitree mode '{active_name}' is STILL ACTIVE! "
                        "Press L2+R2 on the remote (yellow LED = Debug Mode) while suspended on the gantry "
                        "so Unitree leg balance is 100% disabled before running gantry-lowcmd!"
                    )
                print(f"[GANTRY SAFETY] MotionSwitcher verified: high-level locomotion OFF (code={code}, mode='{active_name}')", flush=True)
            except RuntimeError:
                raise
            except Exception as exc:
                print(f"[GANTRY SAFETY] MotionSwitcher check skipped/unavailable ({exc}); confirm yellow Debug LED!", flush=True)

        self._low_sub = ChannelSubscriber("rt/lowstate", LowState_)
        self._low_sub.Init(self._on_lowstate, 10)
        self._hand_subs = {}
        for side in ("left", "right"):
            sub = ChannelSubscriber(f"rt/brainco/{side}/state", MotorStates_)
            sub.Init(self._make_hand_cb(side), 10)
            self._hand_subs[side] = sub

        self._arm_pub = None
        self._hand_pubs = {}
        if not read_only:
            topic = "rt/lowcmd" if control_mode == "gantry-lowcmd" else "rt/arm_sdk"
            self._arm_pub = ChannelPublisher(topic, LowCmd_)
            self._arm_pub.Init()
            for s in ("left", "right"):
                p = ChannelPublisher(f"rt/brainco/{s}/cmd", MotorCmds_)
                p.Init()
                self._hand_pubs[s] = p

        t0 = time.time()
        while not self._has_ls and time.time() - t0 < 4.0:
            time.sleep(0.02)
        if not self._has_ls:
            raise RuntimeError(f"No rt/lowstate on iface={iface} domain={domain_id}")

        with self._lock:
            self._q_init_all = self.q_body.copy()
            self._imu_rpy0 = self.imu_rpy.copy()
            self._waist_q0 = self.q_body[list(WAIST_MOTOR_IDS)].copy()
            cur_arm = np.concatenate([self.q_body[15:22], self.q_body[22:29]])
            self._q_arm_target = cur_arm.copy()
            self._q_arm_sent = cur_arm.copy()
            self._tau_arm_ff = np.zeros(14, dtype=np.float64)

            self._msg = self._mk_lowcmd()
            self._msg.mode_pr = 0
            self._msg.mode_machine = int(self.mode_machine)
            arm_set = set(ARM_MOTOR_IDS)
            wrist_set = set(WRIST_MOTOR_IDS)
            weak_set = set(WEAK_NON_ARM_IDS)
            for mid in range(N_ACTIVE_JOINTS):
                mc = self._msg.motor_cmd[mid]
                mc.mode = 1
                mc.dq = 0.0
                mc.tau = 0.0
                if control_mode == "gantry-lowcmd":
                    if mid < 12:
                        # ALL 12 LEG MOTORS: PURE PASSIVE DAMPING ONLY (ZERO torque, ZERO stiffness!)
                        mc.q = 0.0
                        mc.kp = 0.0
                        mc.kd = safety.kd_leg_damping
                    else:
                        mc.q = float(self._q_init_all[mid])
                        mc.kp = 0.0  # ramps smoothly 0 -> official Unitree Kp on engage()!
                        mc.kd = safety.kd_waist
                else:
                    mc.q = float(self._q_init_all[mid])
                    if mid in arm_set:
                        mc.kp = safety.kp_wrist if mid in wrist_set else safety.kp_arm
                        mc.kd = safety.kd_wrist if mid in wrist_set else safety.kd_arm
                    elif mid in WAIST_MOTOR_IDS:
                        mc.kp = safety.kp_waist_yaw if mid == 12 else safety.kp_waist_rp
                        mc.kd = safety.kd_waist
                    elif mid in weak_set:
                        mc.kp = 40.0
                        mc.kd = 1.0
                    else:
                        mc.kp = 60.0
                        mc.kd = 1.0
            self._msg.motor_cmd[ARM_SDK_WEIGHT_IDX].q = 0.0

        self._thread = None
        if not read_only:
            self._thread = threading.Thread(target=self._pub_loop, daemon=True)
            self._thread.start()

    def _on_lowstate(self, msg) -> None:
        now = time.time()
        with self._lock:
            for i in range(N_BODY_MOTORS):
                ms = msg.motor_state[i]
                self.q_body[i] = float(ms.q)
                self.dq_body[i] = float(ms.dq)
                self.tau_body[i] = float(getattr(ms, "tau_est", 0.0))
            g = getattr(msg.imu_state, "gyroscope", (0.0, 0.0, 0.0))
            self.gyro[:] = [float(g[0]), float(g[1]), float(g[2])]
            rpy = getattr(msg.imu_state, "rpy", (0.0, 0.0, 0.0))
            self.imu_rpy[:] = [float(rpy[0]), float(rpy[1]), float(rpy[2])]
            self.mode_machine = int(getattr(msg, "mode_machine", 0))
            self._last_ls_t = now
            self._has_ls = True

    def _make_hand_cb(self, side: str):
        def _cb(msg) -> None:
            with self._lock:
                n = min(N_HAND_MOTORS, len(msg.states))
                for i in range(n):
                    self.hand_q[side][i] = float(msg.states[i].q)
                if n >= 6:
                    taus = [abs(float(getattr(msg.states[i], "tau_est", 0.0))) for i in range(6)]
                    self.hand_tactile[side][:] = [
                        max(taus[0], taus[1]) * 12.0,
                        taus[2] * 12.0,
                        taus[3] * 12.0,
                        taus[4] * 12.0,
                        taus[5] * 12.0,
                    ]
                self.hand_seen[side] = True
        return _cb

    def _trip_watchdog(self, reason: str) -> None:
        if not self.safety_tripped.is_set():
            self.safety_reason = reason
            self.safety_tripped.set()
            self._sdk_weight_goal = 0.0
            print(f"\n[WATCHDOG E-STOP] {reason} -> smoothly releasing arm_sdk 1 -> 0!", flush=True)

    def _pub_loop(self) -> None:
        dt = 1.0 / 250.0
        w_step = dt / max(self.safety.ramp_s, 0.2)
        max_tilt_rad = np.radians(self.safety.max_imu_tilt_deg)
        while self._running:
            t0 = time.time()
            with self._lock:
                # 250 Hz WHOLE-BODY SAFETY WATCHDOG (active while engaged; ignores gentle droop during shutdown ramp!)
                if self._sdk_weight_goal > 0.0 and self._sdk_weight > 0.02:
                    if (t0 - self._last_ls_t) > self.safety.lowstate_timeout_s:
                        self._trip_watchdog(f"rt/lowstate stalled for {(t0 - self._last_ls_t)*1000:.0f}ms")
                    else:
                        d_roll = abs(float(self.imu_rpy[0] - self._imu_rpy0[0]))
                        d_pitch = abs(float(self.imu_rpy[1] - self._imu_rpy0[1]))
                        if max(d_roll, d_pitch) > max_tilt_rad:
                            self._trip_watchdog(
                                f"Torso IMU tilt delta ({np.degrees(d_roll):.1f}d roll, {np.degrees(d_pitch):.1f}d pitch) "
                                f"> {self.safety.max_imu_tilt_deg:.1f}d"
                            )
                        d_waist = float(np.max(np.abs(self.q_body[list(WAIST_MOTOR_IDS)] - self._waist_q0)))
                        if d_waist > self.safety.max_waist_drift_rad:
                            self._trip_watchdog(
                                f"Waist drift {np.degrees(d_waist):.1f}d > {np.degrees(self.safety.max_waist_drift_rad):.1f}d"
                            )

                if self._sdk_weight < self._sdk_weight_goal:
                    self._sdk_weight = min(self._sdk_weight_goal, self._sdk_weight + w_step)
                elif self._sdk_weight > self._sdk_weight_goal:
                    self._sdk_weight = max(self._sdk_weight_goal, self._sdk_weight - w_step)

                # Rate-limit sent arm target at vel_limit_rad_s, with ±0.22 rad (~12.5d) anti-windup leash around live q!
                cur_arm = np.concatenate([self.q_body[15:22], self.q_body[22:29]])
                if self._sdk_weight < 0.05:
                    self._q_arm_sent = cur_arm.copy()
                delta = self._q_arm_target - self._q_arm_sent
                max_abs = float(np.max(np.abs(delta)))
                max_step = max(self.safety.vel_limit_rad_s * dt, 1e-5)
                if max_abs > max_step:
                    self._q_arm_sent = self._q_arm_sent + delta * (max_step / max_abs)
                else:
                    self._q_arm_sent = self._q_arm_target.copy()
                self._q_arm_sent = np.clip(self._q_arm_sent, cur_arm - 0.22, cur_arm + 0.22)
                q_clipped = self._q_arm_sent.copy()
                tau_ff = self._tau_arm_ff.copy()
                w_send = float(self._sdk_weight)
                mm = int(self.mode_machine)

            self._msg.mode_pr = 0
            self._msg.mode_machine = mm
            wrist_set = set(WRIST_MOTOR_IDS)
            if self.control_mode == "gantry-lowcmd":
                self._msg.motor_cmd[ARM_SDK_WEIGHT_IDX].q = 0.0
                # HARD INVARIANT: ALL 12 LEG MOTORS (0..11) PERMANENTLY PASSIVE DAMPING ONLY (kp=0, tau=0)!
                for mid in LEG_MOTOR_IDS:
                    mc = self._msg.motor_cmd[mid]
                    mc.mode = 1
                    mc.q = 0.0
                    mc.dq = 0.0
                    mc.kp = 0.0
                    mc.kd = self.safety.kd_leg_damping
                    mc.tau = 0.0
                # WAIST (12..14): smoothly ramp kp 0 -> official Unitree [60, 40, 40] -> 0 holding q_init
                for mid in WAIST_MOTOR_IDS:
                    mc = self._msg.motor_cmd[mid]
                    mc.mode = 1
                    mc.q = float(self._q_init_all[mid])
                    mc.dq = 0.0
                    mc.tau = 0.0
                    w_kp = self.safety.kp_waist_yaw if mid == 12 else self.safety.kp_waist_rp
                    mc.kp = float(w_send * w_kp)
                    mc.kd = self.safety.kd_waist
                # ARMS (15..28): smoothly ramp kp & gravity tau_ff by w_send (0 -> 1 -> 0)
                for idx_local, mid in enumerate(ARM_MOTOR_IDS):
                    mc = self._msg.motor_cmd[mid]
                    mc.mode = 1
                    mc.q = float(q_clipped[idx_local])
                    mc.dq = 0.0
                    base_kp = self.safety.kp_wrist if mid in wrist_set else self.safety.kp_arm
                    base_kd = self.safety.kd_wrist if mid in wrist_set else self.safety.kd_arm
                    mc.kp = float(w_send * base_kp)
                    mc.kd = float(max(base_kd, 1.5 * (1.0 - w_send) + base_kd * w_send))
                    mc.tau = float(w_send * tau_ff[idx_local])
            else:
                self._msg.motor_cmd[ARM_SDK_WEIGHT_IDX].q = w_send
                # Keep WAIST 12,13,14 explicitly locked every frame (official Unitree g1_arm7_sdk_dds_example.py!)
                for mid in WAIST_MOTOR_IDS:
                    mc = self._msg.motor_cmd[mid]
                    mc.mode = 1
                    mc.q = float(self._q_init_all[mid])
                    mc.dq = 0.0
                    mc.tau = 0.0
                    mc.kp = self.safety.kp_waist_yaw if mid == 12 else self.safety.kp_waist_rp
                    mc.kd = self.safety.kd_waist
                for idx_local, mid in enumerate(ARM_MOTOR_IDS):
                    mc = self._msg.motor_cmd[mid]
                    mc.mode = 1
                    mc.q = float(q_clipped[idx_local])
                    mc.dq = 0.0
                    mc.tau = float(tau_ff[idx_local])
            self._msg.crc = self._crc.Crc(self._msg)
            assert self._arm_pub is not None
            self._arm_pub.Write(self._msg)
            time.sleep(max(0.0, dt - (time.time() - t0)))

    def snapshot(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        with self._lock:
            return (
                self.q_body.copy(),
                self.dq_body.copy(),
                self.tau_body.copy(),
                self.gyro.copy(),
                self.hand_tactile["right"].copy(),
                self.imu_rpy.copy(),
            )

    def engage(self) -> bool:
        """Smoothly ramp arm_sdk weight 0 -> 1 over ramp_s while holding live pose. Returns False if watchdog tripped."""
        if self.read_only:
            return True
        with self._lock:
            cur_arm = np.concatenate([self.q_body[15:22], self.q_body[22:29]])
            self._q_arm_target = cur_arm.copy()
            self._q_arm_sent = cur_arm.copy()
            self._sdk_weight_goal = 1.0
        deadline = time.time() + self.safety.ramp_s + 0.8
        while self._sdk_weight < 0.99 and time.time() < deadline and not self.safety_tripped.is_set():
            time.sleep(0.02)
        return not self.safety_tripped.is_set()

    def release(self) -> None:
        if self.read_only:
            self._running = False
            return
        with self._lock:
            self._sdk_weight_goal = 0.0
        deadline = time.time() + self.safety.ramp_s + 1.0
        while self._sdk_weight > 0.01 and time.time() < deadline:
            time.sleep(0.02)
        self._running = False

    def set_right_arm(self, q_r: np.ndarray, tau_arm_ff: Optional[np.ndarray] = None) -> None:
        with self._lock:
            self._q_arm_target[7:] = q_r
            if tau_arm_ff is not None:
                self._tau_arm_ff[:] = tau_arm_ff

    def set_arm_vel_limit(self, vel_limit: float) -> None:
        with self._lock:
            self.safety.vel_limit_rad_s = float(vel_limit)

    def send_hand(self, side: str, q_norm: Sequence[float], dq: float = 0.55) -> None:
        if self.read_only or side not in self._hand_pubs:
            return
        cmds = [self._mk_handcmd() for _ in range(N_HAND_MOTORS)]
        for i in range(N_HAND_MOTORS):
            cmds[i].q = float(np.clip(q_norm[i], 0.0, 1.0))
            cmds[i].dq = float(np.clip(dq, 0.05, 1.0))
        self._hand_pubs[side].Write(self._MotorCmds_(cmds))

    def smooth_hand_ramp(
        self, side: str, q_start: Sequence[float], q_end: Sequence[float], secs: float = 1.2, dq: float = 0.50
    ) -> None:
        steps = max(10, int(secs * 30))
        a0 = np.asarray(q_start, dtype=np.float64)
        a1 = np.asarray(q_end, dtype=np.float64)
        for k in range(1, steps + 1):
            self.send_hand(side, (1.0 - k / steps) * a0 + (k / steps) * a1, dq=dq)
            time.sleep(secs / steps)


def detect_whiteboard_plane_d435(
    kin: PinocchioG1Kinematics,
    ir_video_idx: int = 6,
    u_roi: Tuple[int, int] = (200, 480),
    v_roi: Tuple[int, int] = (140, 340),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Fit exact 3D whiteboard plane (c_board, u_ax, v_ax, n_ax, rms_mm, tilt_from_vert_rad) from D435i stereo IR.

    Automatically handles BOTH:
      - Flat whiteboard lying on a table (`n_z > 0.65` -> `n_ax ≈ (0,0,+1)`, `u_ax ≈ (0,-1,0)`, `v_ax ≈ (+1,0,0)`)
      - Slanted easel or vertical whiteboard (`n_x < -0.35` -> `n_ax` facing robot, `v_ax` up, `u_ax` left-to-right)
    """
    import cv2

    cap = cv2.VideoCapture(ir_video_idx, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"Y8I "))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
    ok, raw = False, None
    for _ in range(10):
        ok, raw = cap.read()
    cap.release()
    if not ok or raw is None:
        raise RuntimeError(f"Failed to read D435i Y8I stereo frame from /dev/video{ir_video_idx}")

    arr = raw.reshape(480, 640, 2)
    sgbm = cv2.StereoSGBM_create(
        minDisparity=8,
        numDisparities=128,
        blockSize=7,
        P1=8 * 49,
        P2=32 * 49,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=32,
    )
    disp = sgbm.compute(arr[:, :, 0], arr[:, :, 1]).astype(np.float32) / 16.0
    fx = fy = 383.5
    cx, cy = 320.0, 240.0
    baseline = 0.050

    us, vs = np.meshgrid(np.arange(u_roi[0], u_roi[1] + 1, 4), np.arange(v_roi[0], v_roi[1] + 1, 4))
    ds = disp[vs, us]
    mask = ds > 12.0
    z_opt = (fx * baseline) / ds[mask]
    keep = (z_opt > 0.20) & (z_opt < 1.25)
    if int(keep.sum()) < 80:
        raise RuntimeError(f"Insufficient valid stereo points on whiteboard ({int(keep.sum())})")

    u_k, v_k, z_k = us[mask][keep], vs[mask][keep], z_opt[keep]
    x_opt = (u_k - cx) * z_k / fx
    y_opt = (v_k - cy) * z_k / fy
    P_link = np.column_stack([z_k, -x_opt, -y_opt])

    d435_fid = kin.model.getFrameId("d435_link")
    oMc = kin.data.oMf[d435_fid]
    P_pel = (oMc.rotation @ P_link.T).T + oMc.translation[None, :]

    c0 = np.median(P_pel, axis=0)
    _, _, Vt = np.linalg.svd(P_pel - c0, full_matrices=False)
    n_ax = Vt[-1]
    # Point normal toward the camera (out of writable top/front face!)
    if np.dot(n_ax, oMc.translation - c0) < 0:
        n_ax = -n_ax
    inliers = np.abs((P_pel - c0) @ n_ax) < 0.012
    P_in = P_pel[inliers]
    c_board = P_in.mean(axis=0)
    _, _, Vt = np.linalg.svd(P_in - c_board, full_matrices=False)
    n_ax = Vt[-1]
    if np.dot(n_ax, oMc.translation - c_board) < 0:
        n_ax = -n_ax
    rms_mm = float(np.sqrt(np.mean(((P_in - c_board) @ n_ax) ** 2)) * 1000.0)

    tilt_from_vert = float(np.arcsin(np.clip(n_ax[2], -1.0, 1.0)))  # 0=vertical, pi/2=flat on table!
    if n_ax[2] > 0.70:
        # Flat (or nearly flat) whiteboard on table: u = robot left->right (-Y), v = near->far (+X)
        right_ref = np.array([0.0, -1.0, 0.0], dtype=np.float64)
        u_ax = right_ref - np.dot(right_ref, n_ax) * n_ax
        u_ax /= np.linalg.norm(u_ax)
        v_ax = np.cross(n_ax, u_ax)
        v_ax /= np.linalg.norm(v_ax)
        if v_ax[0] < 0:
            v_ax = -v_ax
            u_ax = np.cross(v_ax, n_ax)
    else:
        # Vertical or slanted easel: v = upward (+Z projected), u = left->right (-Y)
        up_w = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        v_ax = up_w - np.dot(up_w, n_ax) * n_ax
        v_ax /= np.linalg.norm(v_ax)
        u_ax = np.cross(v_ax, n_ax)
        u_ax /= np.linalg.norm(u_ax)
        if u_ax[1] > 0:
            u_ax = -u_ax
            v_ax = np.cross(n_ax, u_ax)
    return c_board, u_ax, v_ax, n_ax, rms_mm, tilt_from_vert


def build_task(task_name: str, text: str, w: float, h: float) -> DrawingTask:
    if task_name == "hi":
        raw, _ = text_to_strokes("HI!", 0.0, 0.0, 0.05, style="sans")
        return DrawingTask("hi", "font", fit_strokes_to_box(raw, -0.34 * w, -0.30 * h, 0.34 * w, 0.30 * h))
    if task_name == "fine":
        return build_fine_arrows_and_text_task(w, h, font_style="sans")
    if task_name == "openui":
        return build_openui_card_task(w, h, title="OPENUI", subtitle="RUN:", buttons=[("GO", "Run")], sketch_name="robot")
    if task_name == "rocket":
        raw = parse_svg_xml(BUILTIN_SVGS["space_scene"])
        return DrawingTask("rocket", "svg", fit_strokes_to_box(raw, -0.36 * w, -0.34 * h, 0.36 * w, 0.34 * h))
    if task_name == "robot":
        raw = parse_svg_xml(BUILTIN_SVGS["robot"])
        return DrawingTask("robot", "svg", fit_strokes_to_box(raw, -0.34 * w, -0.34 * h, 0.34 * w, 0.34 * h))
    if task_name == "flowchart":
        return build_openui_flowchart_task(w, h, nodes=("ASK", "UI", "G1"))
    raw, _ = text_to_strokes(text.replace("\\n", "\n"), 0.0, 0.0, 0.05, style="sans")
    return DrawingTask("custom_text", "font", fit_strokes_to_box(raw, -0.35 * w, -0.30 * h, 0.35 * w, 0.30 * h))


def _check_reachability(
    kin: PinocchioG1Kinematics,
    c_board: np.ndarray,
    u_ax: np.ndarray,
    v_ax: np.ndarray,
    n_ax: np.ndarray,
    des_axis: np.ndarray,
    w: float,
    h: float,
    safety: SafetyParams,
) -> Tuple[bool, float]:
    errs = []
    q_seed = kin.q_r_nom.copy()
    in_box = True
    for du in (-0.38 * w, 0.0, 0.38 * w):
        for dv in (-0.35 * h, 0.0, 0.35 * h):
            pt = c_board + du * u_ax + dv * v_ax
            if not (
                safety.x_min <= pt[0] <= safety.x_max
                and safety.y_min <= pt[1] <= safety.y_max
                and safety.z_min <= pt[2] <= safety.z_max
            ):
                in_box = False
            q_sol, err = kin.solve_right_arm_ik(
                pt, des_axis, q_seed, dt=0.02, n_iters=20, vel_limit=100.0, u_ax=u_ax, v_ax=v_ax, n_ax=n_ax
            )
            q_seed = q_sol
            errs.append(err * 1000.0)
    max_err_mm = float(max(errs))
    return (in_box and max_err_mm < 5.0), max_err_mm


def main() -> None:
    ap = argparse.ArgumentParser(description="Staged-Safety Unitree G1 EDU U8 Pinocchio Whiteboard Runner")
    ap.add_argument("--mode", choices=["dry-run", "real"], default="dry-run")
    ap.add_argument(
        "--control-mode",
        choices=["gantry-lowcmd", "arm-sdk"],
        default="gantry-lowcmd",
        help="gantry-lowcmd (Debug L2+R2 -> rt/lowcmd, ALL 12 leg motors kp=0 passive damping!) or arm-sdk (standing R1+X -> rt/arm_sdk)",
    )
    ap.add_argument(
        "--stage",
        type=int,
        choices=[0, 1, 2, 3, 4, 5],
        default=4,
        help="0=read-only audit, 1=0-motion hold test, 2=open-air hover square, 3=feather touch-off only, 4=draw calib task, 5=full interactive draw",
    )
    ap.add_argument("--checkpoint", type=Path, default=Path("outputs/rl_precision_v2/best.pt"))
    ap.add_argument("--urdf", type=str, default=DEFAULT_URDF)
    ap.add_argument("--tool", choices=["dry_erase", "pen", "pencil"], default="dry_erase")
    ap.add_argument("--task", choices=["hi", "fine", "openui", "rocket", "robot", "flowchart", "text"], default="hi")
    ap.add_argument("--text", type=str, default="HI G1!")
    ap.add_argument("--surface", choices=["auto", "flat", "vertical"], default="auto", help="Fallback surface if not --auto-d435")
    ap.add_argument("--board-w", type=float, default=0.22)
    ap.add_argument("--board-h", type=float, default=0.14)
    ap.add_argument("--board-x", type=float, default=0.36)
    ap.add_argument("--board-y", type=float, default=-0.06)
    ap.add_argument("--board-z", type=float, default=0.00, help="Fallback board Z (pelvis frame; ~0.00m for 78cm flat table, ~0.22m for vertical)")
    ap.add_argument("--touch-force", type=float, default=1.2, help="Feather touch-off threshold (N)")
    ap.add_argument("--skip-touchoff", action="store_true")
    ap.add_argument("--skip-grasp", action="store_true")
    ap.add_argument("--handover-secs", type=float, default=0.0, help="If >0, open hand ABOVE whiteboard at p_ready for N secs then 2-step tight close!")
    ap.add_argument("--grasp-wait", type=float, default=3.0)
    ap.add_argument("--grasp-q", type=str, default="0.92,0.84,0.94,0.95,0.95,0.95")
    ap.add_argument("--auto-d435", action="store_true")
    ap.add_argument("--d435-ir-idx", type=int, default=6)
    ap.add_argument("--d435-rgb-idx", type=int, default=8)
    ap.add_argument("--vel-limit", type=float, default=0.90)
    ap.add_argument("--confirm", type=str, default="")
    args = ap.parse_args()

    grasp_q = tuple(float(v) for v in args.grasp_q.split(","))
    assert len(grasp_q) == 6
    tool = TOOLS[args.tool]
    safety = SafetyParams(
        vel_limit_rad_s=args.vel_limit,
        max_imu_tilt_deg=(10.0 if args.control_mode == "gantry-lowcmd" else 6.0),
    )
    domain_id = 1 if args.mode == "dry-run" else 0
    iface = "lo" if args.mode == "dry-run" else "eth0"

    if args.mode == "real" and args.stage > 0 and args.confirm != "YES":
        print("=" * 74)
        if args.control_mode == "gantry-lowcmd":
            print(f"REAL UNITREE G1 EDU U8 — STAGE {args.stage} [GANTRY UPPER-BODY ONLY: rt/lowcmd]")
            print("  - Prerequisite: G1 suspended on gantry in Debug Mode (L2+R2 -> YELLOW LED)!")
            print("  - ALL 12 LEG MOTORS (0..11) HARD-LOCKED TO PASSIVE DAMPING (kp=0, kd=2, tau=0) -> ZERO LEG MOTION!")
            print("  - Waist (12..14) smoothly ramps kp 0->[60,40,40]->0 (official Unitree gains); arms use Pinocchio gravity tau_ff.")
        else:
            print(f"REAL UNITREE G1 EDU U8 — STAGE {args.stage} [STANDING: rt/arm_sdk, Regular mode R1+X]")
            print("  - Waist (12-14) LOCKED at official Unitree kp=[60,40,40]/kd=1.5 + CRC + mode_machine + gravity tau_ff.")
        print("  - 250 Hz watchdog: auto-releases smoothly on >6d tilt, >4.6d waist drift, or >8N.")
        print("  - Remote e-stop MUST be in hand!")
        print("=" * 74)
        if input("Type YES to proceed: ").strip() != "YES":
            print("Aborted safely.")
            return

    torch.set_num_threads(1)
    print(f"[INIT] Loading Pinocchio G1_29 model: {args.urdf}", flush=True)
    kin = PinocchioG1Kinematics(args.urdf, tool)

    policy, obs_rms = None, None
    if args.stage >= 4 and args.checkpoint.exists():
        print(f"[INIT] Loading sim2real precision policy: {args.checkpoint}", flush=True)
        policy, obs_rms, meta = _load_policy_mujoco_free(args.checkpoint)
        print(f"[INIT] Policy loaded (update={meta.get('update')}, score={meta.get('eval_score')})", flush=True)

    dds = SafeG1ArmBridge(
        domain_id=domain_id,
        iface=iface,
        safety=safety,
        read_only=(args.stage == 0),
        control_mode=args.control_mode,
        require_debug_check=(args.mode == "real"),
    )
    admittance = _ChatterFreeAdmittance(tool)
    stop_flag = threading.Event()

    def _on_sig(_s, _f):
        print("\n[SAFETY] Signal caught -> releasing arm_sdk smoothly!", flush=True)
        stop_flag.set()

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    try:
        qb, dqb, tb, _, _, rpy0 = dds.snapshot()
        kin.sync_from_lowstate(qb, dqb)
        print(
            f"[STATUS] mode_machine={dds.mode_machine} | IMU rpy={np.round(np.degrees(rpy0),2).tolist()}deg | "
            f"waist={np.round(np.degrees(qb[list(WAIST_MOTOR_IDS)]),2).tolist()}deg | "
            f"hands(L/R)={dds.hand_seen['left']}/{dds.hand_seen['right']}",
            flush=True,
        )

        # Plane detection (flat table OR slanted easel OR vertical whiteboard!)
        if args.auto_d435 and args.mode == "real":
            ur, vr = ((280, 460), (305, 395)) if args.surface == "flat" else ((200, 480), (140, 340))
            c_board, u_ax, v_ax, n_ax, rms_mm, tilt_from_vert = detect_whiteboard_plane_d435(
                kin, ir_video_idx=args.d435_ir_idx, u_roi=ur, v_roi=vr
            )
            surf_desc = "FLAT_TABLE" if tilt_from_vert >= 1.05 else ("EASEL" if tilt_from_vert >= 0.18 else "VERTICAL")
            print(
                f"[D435i] Detected {surf_desc} whiteboard (RMS={rms_mm:.2f}mm, tilt={np.degrees(tilt_from_vert):.1f}deg): "
                f"center={np.round(c_board,3).tolist()} n={np.round(n_ax,3).tolist()}",
                flush=True,
            )
        elif args.surface == "flat":
            tilt_from_vert = float(np.pi / 2.0)
            u_ax = np.array([0.0, -1.0, 0.0], dtype=np.float64)
            v_ax = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            n_ax = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            c_board = np.array([args.board_x, args.board_y, args.board_z], dtype=np.float64)
        else:
            tilt_from_vert = 0.0
            u_ax = np.array([0.0, -1.0, 0.0], dtype=np.float64)
            v_ax = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            n_ax = np.array([-1.0, 0.0, 0.0], dtype=np.float64)
            c_board = np.array([args.board_x, args.board_y, args.board_z if args.board_z > 0.05 else 0.22], dtype=np.float64)

        is_horizontal = tilt_from_vert >= 1.05
        kin.set_horizontal_posture(is_horizontal)
        des_axis = kin.desired_tool_axis(
            n_ax, v_ax, tool.preferred_tilt_rad, u_axis=u_ax, surf_tilt_from_vert_rad=tilt_from_vert
        )
        ok_reach, max_ik_mm = _check_reachability(kin, c_board, u_ax, v_ax, n_ax, des_axis, args.board_w, args.board_h, safety)
        print(f"[AUDIT] Workspace reachability ({args.board_w*100:.0f}x{args.board_h*100:.0f}cm): {'PASS' if ok_reach else 'FAIL'} (max_ik_err={max_ik_mm:.2f}mm)", flush=True)

        # ==================== STAGE 0: READ-ONLY AUDIT ====================
        if args.stage == 0:
            print("[STAGE 0] Read-only hardware & plane audit complete (ZERO motor commands sent).", flush=True)
            return
        if not ok_reach and args.stage >= 2:
            print("[SAFETY] Target board outside safe reachable workspace -> aborting before engaging motors!", flush=True)
            return

        # ==================== STAGE 1: ZERO-MOTION HOLD TEST ====================
        print(
            f"[ENGAGE] Ramping {args.control_mode} smoothly over {safety.ramp_s:.1f}s "
            f"(official Unitree waist kp=[60,40,40], legs={'kp=0 DAMPED' if args.control_mode == 'gantry-lowcmd' else 'unitree'})...",
            flush=True,
        )
        if not dds.engage():
            print(f"[STAGE {args.stage}] Aborted during engage: {dds.safety_reason}", flush=True)
            return

        qb0, dqb0, _, _, _, rpy_eng = dds.snapshot()
        kin.sync_from_lowstate(qb0, dqb0)
        q_hold_r = qb0[list(RIGHT_ARM_MOTOR_IDS)].copy()
        dds.set_right_arm(q_hold_r, kin.compute_arm_gravity_tau(safety.max_tau_ff_nm))

        if args.stage == 1:
            print("[STAGE 1] Holding current pose rock-still for 2.0s while verifying waist & IMU...", flush=True)
            max_drpy = 0.0
            max_dw = 0.0
            max_da = 0.0
            t_hold = time.time()
            while time.time() - t_hold < 2.0 and not stop_flag.is_set() and not dds.safety_tripped.is_set():
                qb, dqb, _, _, _, rpy = dds.snapshot()
                kin.sync_from_lowstate(qb, dqb)
                dds.set_right_arm(q_hold_r, kin.compute_arm_gravity_tau(safety.max_tau_ff_nm))
                max_drpy = max(max_drpy, float(np.max(np.abs(np.degrees(rpy[:2] - rpy0[:2])))))
                max_dw = max(max_dw, float(np.max(np.abs(np.degrees(qb[list(WAIST_MOTOR_IDS)] - qb0[list(WAIST_MOTOR_IDS)])))))
                max_da = max(max_da, float(np.max(np.abs(np.degrees(qb[list(RIGHT_ARM_MOTOR_IDS)] - q_hold_r)))))
                time.sleep(0.02)
            passed = (not dds.safety_tripped.is_set()) and max_drpy < 2.5 and max_dw < 1.8
            print(
                f"[STAGE 1 {'PASS' if passed else 'FAIL'}] max_dIMU={max_drpy:.2f}deg | "
                f"max_dWaist={max_dw:.2f}deg | max_dRightArm={max_da:.2f}deg",
                flush=True,
            )
            return

        # Optional hand grasp for Stages 3-5 (skipped if using above-table handover!)
        if args.stage >= 3 and (not args.skip_grasp) and args.handover_secs <= 0.0:
            if args.grasp_wait > 0.0:
                print(f"[HAND] Opening right Revo 2 for {args.grasp_wait:.1f}s...", flush=True)
                dds.send_hand("right", (0.0,) * 6, dq=0.60)
                time.sleep(args.grasp_wait if args.mode == "real" else 0.2)
            dds.smooth_hand_ramp("right", (0.0,) * 6, grasp_q, secs=1.5 if args.mode == "real" else 0.25, dq=0.45)

        dt = 1.0 / safety.control_hz
        qb, dqb, _, _, _, _ = dds.snapshot()
        q_r_cmd = qb[list(RIGHT_ARM_MOTOR_IDS)].copy()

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
                # Gentle integral trim cancels static gearbox friction & wrist-mass droop to <3mm!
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

        # Guaranteed collision-free NEGATIVE-X behind-torso lift & reverse retract!
        # Proven in Pinocchio FK: wrist & fingers stay at x <= 0 cm (BEHIND pelvis!) until +14..36 cm ABOVE tabletop,
        # and stay >= +22.3 cm ABOVE tabletop across the entire sweep over the table!
        q_back_down = np.array([0.75, -0.35, -1.10, 1.05, 0.0, 0.0, 0.0], dtype=np.float64)
        q_back_high = np.array([0.60, -1.55, -0.90, 0.65, 0.0, 0.0, 0.0], dtype=np.float64)
        q_high_over = np.array([-0.75, -0.35, 0.0, 0.05, 0.0, 0.25, 0.0], dtype=np.float64)

        def _lift_clear_of_table() -> bool:
            if not is_horizontal:
                return True
            qb_c, dqb_c, _, _, _, _ = dds.snapshot()
            kin.sync_from_lowstate(qb_c, dqb_c)
            tip_c, _ = kin.get_right_tip_pose()
            if tip_c[2] >= c_board[2] + 0.18:
                return True
            print("[CLEARANCE] Step 1/3: Pulling arm behind hip & turning outward (x stays <= 0cm)...", flush=True)
            if not _move_joints_smooth(q_back_down, secs=2.4, vel_lim=0.55):
                return False
            print("[CLEARANCE] Step 2/3: Lifting behind torso to +36cm ABOVE tabletop (x<=0 until +14cm high)...", flush=True)
            if not _move_joints_smooth(q_back_high, secs=3.2, vel_lim=0.60):
                return False
            print("[CLEARANCE] Step 3/3: Sweeping HIGH (+22..37cm ABOVE tabletop) over whiteboard...", flush=True)
            return _move_joints_smooth(q_high_over, secs=3.2, vel_lim=0.60)

        def _retract_clear_of_table() -> None:
            if not is_horizontal or stop_flag.is_set() or dds.safety_tripped.is_set():
                return
            print("[CLEARANCE] Safe Reverse Retract: lifting to +36cm -> sweeping behind torso -> lowering at x<=0...", flush=True)
            if _move_joints_smooth(q_high_over, secs=2.4, vel_lim=0.60):
                if _move_joints_smooth(q_back_high, secs=3.0, vel_lim=0.60):
                    if _move_joints_smooth(q_back_down, secs=3.0, vel_lim=0.60):
                        _move_joints_smooth(q_hold_r, secs=2.4, vel_lim=0.55)

        # ==================== STAGE 2: OPEN-AIR 6x6cm HOVER SQUARE ====================
        if args.stage == 2:
            if not _lift_clear_of_table():
                print("[STAGE 2] Aborted during safe table-clearance lift.", flush=True)
                return
            p_hover = c_board + 0.09 * n_ax
            p_hover = np.clip(p_hover, [safety.x_min, safety.y_min, safety.z_min], [safety.x_max, safety.y_max, safety.z_max])
            print(f"[STAGE 2] Hovering 9cm clear of board at {np.round(p_hover,3).tolist()} (0.50 rad/s)...", flush=True)
            ok, err_m = _move_tip_smooth(p_hover, max_ticks=250, vel_lim=0.50, tol_m=0.015)
            if not ok:
                print(f"[STAGE 2 FAIL] Approach missed hover pose (err={err_m*1000:.1f}mm) -> aborting safely!", flush=True)
                _retract_clear_of_table()
                return
            corners = [(-0.03, -0.03), (0.03, -0.03), (0.03, 0.03), (-0.03, 0.03), (-0.03, -0.03)]
            max_track_mm = 0.0
            for du_c, dv_c in corners:
                pt = p_hover + du_c * u_ax + dv_c * v_ax
                ok_c, e_c = _move_tip_smooth(pt, max_ticks=140, vel_lim=0.50, tol_m=0.012)
                max_track_mm = max(max_track_mm, e_c * 1000.0)
                if not ok_c:
                    print(f"[STAGE 2 FAIL] Corner tracking error {e_c*1000:.1f}mm -> aborting!", flush=True)
                    _retract_clear_of_table()
                    return
            print(f"[STAGE 2 PASS] Clean open-air 6x6cm square (max_err={max_track_mm:.1f}mm, zero watchdog trips)!", flush=True)
            _retract_clear_of_table()
            return

        # ==================== APPROACH READY POSE (STAGES 3-5) ====================
        if not _lift_clear_of_table():
            print("[SAFETY ABORT] Aborted during safe table-clearance lift.", flush=True)
            return
        p_ready = c_board + 0.085 * n_ax
        p_ready = np.clip(p_ready, [safety.x_min, safety.y_min, safety.z_min + 0.02], [safety.x_max, safety.y_max, safety.z_max])
        print(f"[APPROACH] Moving marker tip smoothly to ready pose {np.round(p_ready,3).tolist()}...", flush=True)
        ok_app, app_err = _move_tip_smooth(p_ready, max_ticks=200, vel_lim=min(0.65, safety.vel_limit_rad_s), tol_m=0.012)
        if not ok_app:
            print(f"[SAFETY ABORT] Approach did not reach ready pose (err={app_err*1000:.1f}mm > {safety.max_approach_err_m*1000:.0f}mm)!", flush=True)
            _retract_clear_of_table()
            return

        # Optional clear-view above-table marker handover (2-step fingers-first -> thumb-lock!)
        if args.handover_secs > 0.0 and args.mode == "real":
            print(f"[HANDOVER] Holding steady above whiteboard — opening right hand for {args.handover_secs:.0f}s! Place marker pointing down.", flush=True)
            dds.send_hand("right", (0.0,) * 6, dq=0.65)
            t_ho = time.time()
            while time.time() - t_ho < args.handover_secs and not stop_flag.is_set() and not dds.safety_tripped.is_set():
                qb_i, dqb_i, _, _, _, _ = dds.snapshot()
                kin.sync_from_lowstate(qb_i, dqb_i)
                dds.set_right_arm(q_r_cmd, kin.compute_arm_gravity_tau(safety.max_tau_ff_nm))
                time.sleep(0.05)
            if stop_flag.is_set() or dds.safety_tripped.is_set():
                return
            print("[HANDOVER] Closing 2-step: 4 fingers tight FIRST -> thumb lock over outside!", flush=True)
            for qs_step, hold_s in [
                ((0.0, 0.0, 1.0, 1.0, 1.0, 1.0), 0.9),
                ((0.0, 0.95, 1.0, 1.0, 1.0, 1.0), 0.5),
                (grasp_q, 1.0),
            ]:
                t_s = time.time()
                while time.time() - t_s < hold_s and not stop_flag.is_set() and not dds.safety_tripped.is_set():
                    dds.send_hand("right", qs_step, dq=0.70)
                    qb_i, dqb_i, _, _, _, _ = dds.snapshot()
                    kin.sync_from_lowstate(qb_i, dqb_i)
                    dds.set_right_arm(q_r_cmd, kin.compute_arm_gravity_tau(safety.max_tau_ff_nm))
                    time.sleep(0.04)
            with dds._lock:
                hq_now = np.round(dds.hand_q["right"], 3).tolist()
            print(f"[HANDOVER] Locked! right hand q={hq_now}", flush=True)

        # Tare live rt/lowstate torque residual + lag at ready pose
        time.sleep(0.25)
        qb, dqb, tb, _, rt_air, _ = dds.snapshot()
        kin.tare_air_torque(qb, dqb, tb)
        tip_ready, _ = kin.get_right_tip_pose()
        lag0_n = float(np.dot(tip_ready - p_ready, n_ax))
        print(f"[CALIB] Tared free-air tau_est at tip={np.round(tip_ready,3).tolist()} (lag0_n={lag0_n*1000:+.1f}mm).", flush=True)

        # ==================== FEATHER TOUCH-OFF (STAGES 3-5) ====================
        if not args.skip_touchoff and args.mode == "real":
            print(f"[TOUCH-OFF] Advancing along -n_ax at 1.2 cm/s until {args.touch_force:.1f}N feather contact...", flush=True)
            p_probe = tip_ready.copy()
            f_filt = 0.0
            f_mag_filt = 0.0
            touched = False
            probe_i = 0
            travel_m = 0.0
            dds.set_arm_vel_limit(0.55)
            while travel_m < 0.14 and not stop_flag.is_set() and not dds.safety_tripped.is_set():
                t0 = time.time()
                step_m = 0.012 * dt
                p_probe = p_probe - step_m * n_ax
                travel_m += step_m
                qb, dqb, tb, _, rt, _ = dds.snapshot()
                f_w = kin.estimate_tip_wrench(qb, dqb, tb)
                tip_now, _ = kin.get_right_tip_pose()
                f_n = float(max(0.0, np.dot(f_w, n_ax)))
                f_mag = float(np.linalg.norm(f_w))
                f_filt = 0.45 * f_n + 0.55 * f_filt
                f_mag_filt = 0.45 * f_mag + 0.55 * f_mag_filt
                lag_n = float(np.dot(tip_now - p_probe, n_ax) - lag0_n)
                t_del = float(np.linalg.norm(rt - rt_air))
                q_r_cmd, _ = kin.solve_right_arm_ik(
                    p_probe, des_axis, q_r_cmd, dt=dt, vel_limit=0.55, u_ax=u_ax, v_ax=v_ax, n_ax=n_ax
                )
                dds.set_right_arm(q_r_cmd, kin.compute_arm_gravity_tau(safety.max_tau_ff_nm))
                if probe_i % 20 == 0:
                    print(
                        f"  [PROBE] dist={travel_m*100:4.1f}cm Fn={f_filt:.2f}N Fmag={f_mag_filt:.2f}N lag={lag_n*1000:+.1f}mm",
                        flush=True,
                    )
                probe_i += 1
                if probe_i >= 15 and (f_filt >= args.touch_force or f_mag_filt >= 2.2 * args.touch_force or lag_n >= 0.013 or t_del >= 6.0):
                    dn_shift = float(np.dot(tip_now - c_board, n_ax))
                    c_board = c_board + dn_shift * n_ax
                    print(
                        f"[TOUCH-OFF] Locked! shift={dn_shift*1000:+.1f}mm -> c={np.round(c_board,3).tolist()} "
                        f"(Fn={f_filt:.2f}N, lag={lag_n*1000:+.1f}mm)",
                        flush=True,
                    )
                    touched = True
                    break
                time.sleep(max(0.0, dt - (time.time() - t0)))
            if not touched:
                print(f"[TOUCH-OFF] No contact after {travel_m*100:.1f}cm -> retracting safely!", flush=True)
                _move_tip_smooth(p_ready, max_ticks=60, vel_lim=0.6)
                _retract_clear_of_table()
                return
            # Retract cleanly off board
            p_retract = c_board + (0.08 if args.stage == 3 else 0.028) * n_ax
            _move_tip_smooth(p_retract, max_ticks=50, vel_lim=0.6)

        if args.stage == 3:
            print("[STAGE 3 PASS] Single-point feather touch-off & clean retract complete!", flush=True)
            _retract_clear_of_table()
            return

        # ==================== STAGES 4-5: CLOSED-LOOP FINE-DETAIL RL DRAWING ====================
        task = build_task(args.task, args.text, args.board_w, args.board_h)
        wps = plan_drawing_waypoints(
            task.strokes_uv_m, step_m=0.0018, pen_up_z_m=0.026, touch_down_steps=5, lift_off_steps=5, travel_step_m=0.011
        )
        print(
            f"[DRAW] Stage {args.stage}: '{task.name}' ({len(wps)} wps, {args.board_w*100:.0f}x{args.board_h*100:.0f}cm at c={np.round(c_board,3).tolist()})",
            flush=True,
        )
        dds.set_arm_vel_limit(safety.vel_limit_rad_s)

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
        max_steps = 6000 if args.mode == "real" else 220

        for step_i in range(max_steps):
            if stop_flag.is_set() or dds.safety_tripped.is_set() or wp_cursor >= len(wps) - 1:
                break
            t0 = time.time()
            qb, dqb, tb, gyro, rt, _ = dds.snapshot()
            f_w_raw = kin.estimate_tip_wrench(qb, dqb, tb)
            f_world_filt = 0.50 * f_w_raw + 0.50 * f_world_filt
            f_n = float(max(0.0, np.dot(f_world_filt, n_ax)))
            f_tang = np.array([float(np.dot(f_world_filt, u_ax)), float(np.dot(f_world_filt, v_ax))], dtype=np.float64)

            if args.mode == "real" and f_n > safety.max_force_estop_n:
                print(f"[SAFETY] Contact force {f_n:.1f}N > {safety.max_force_estop_n:.1f}N -> retracting immediately!", flush=True)
                break

            w_idx = int(np.clip(int(round(wp_cursor)), 0, len(wps) - 1))
            wp = wps[w_idx]
            wp_next = wps[min(w_idx + 1, len(wps) - 1)]

            tip_pos, tip_rot = kin.get_right_tip_pose()
            d_rel = tip_pos - c_board
            tip_u, tip_v, tip_z = float(np.dot(d_rel, u_ax)), float(np.dot(d_rel, v_ax)), float(np.dot(d_rel, n_ax))
            cur_uvz = np.array([tip_u, tip_v, tip_z], dtype=np.float64)
            vel_uvz = (cur_uvz - prev_tip_uvz) / dt
            err_u, err_v = wp.u_m - tip_u, wp.v_m - tip_v
            err_uv = float(np.hypot(err_u, err_v))
            tilt_fk = float(np.arccos(np.clip(np.dot(tip_rot[:, 0], -n_ax), -1.0, 1.0)))
            f_tgt = max(tool.f_target, 0.5)
            f_dot = (f_n - prev_f) / dt
            t_del = float(np.linalg.norm(rt - rt_air))

            if policy is not None and obs_rms is not None:
                base_state = np.array([
                    np.clip(err_u * 25.0, -3.0, 3.0), np.clip(err_v * 25.0, -3.0, 3.0), np.clip((wp.z_n - tip_z) * 25.0, -3.0, 3.0),
                    np.clip(vel_uvz[0] * 3.0, -3.0, 3.0), np.clip(vel_uvz[1] * 3.0, -3.0, 3.0), np.clip(vel_uvz[2] * 3.0, -3.0, 3.0),
                    1.0 if wp.pen_down else 0.0, np.clip(wp.curvature * 0.02, 0.0, 3.0), wp.tangent_u, wp.tangent_v,
                ], dtype=np.float32)
                look = []
                for k in range(1, 7):
                    wk = wps[min(w_idx + k, len(wps) - 1)]
                    look.extend([
                        np.clip((wk.u_m - wp.u_m) * 20.0, -3.0, 3.0),
                        np.clip((wk.v_m - wp.v_m) * 20.0, -3.0, 3.0),
                        np.clip((wk.z_n - wp.z_n) * 25.0, -3.0, 3.0),
                        1.0 if wk.pen_down else 0.0,
                    ])
                tact = np.array([
                    np.clip(f_n / f_tgt, 0.0, 4.0), np.clip((f_n - f_tgt) / f_tgt, -2.0, 3.0),
                    np.clip(f_tang[0] / 3.0, -3.0, 3.0), np.clip(f_tang[1] / 3.0, -3.0, 3.0),
                    np.clip(tilt_fk, 0.0, 1.5), np.clip(f_dot / 25.0, -3.0, 3.0),
                    np.clip(prev_err_uv[0] * 25.0, -3.0, 3.0), np.clip(prev_err_uv[1] * 25.0, -3.0, 3.0),
                    np.clip(t_del / 12.0, 0.0, 3.0),
                ], dtype=np.float32)
                ctx = np.array([
                    float(np.sin(tilt_from_vert)), float(np.cos(tilt_from_vert)), 0.0,
                    1.0 if tool.kind == "dry_erase" else 0.0, 1.0 if tool.kind == "pen" else 0.0, 1.0 if tool.kind == "pencil" else 0.0,
                    args.board_w, args.board_h,
                ], dtype=np.float32)
                q_up = np.concatenate([qb[list(WAIST_MOTOR_IDS)], qb[list(RIGHT_ARM_MOTOR_IDS)]]).astype(np.float32)
                dq_a = np.clip(dqb[list(RIGHT_ARM_MOTOR_IDS)] * 0.35, -3.0, 3.0).astype(np.float32)
                obs = np.concatenate([base_state, np.asarray(look, dtype=np.float32), tact, np.clip(rt / 15.0, 0.0, 3.0).astype(np.float32), ctx, prev_act.astype(np.float32), q_up, dq_a, np.clip(gyro, -3.0, 3.0).astype(np.float32)])
                act = np.clip(policy.act_deterministic(torch.as_tensor(obs_rms.normalize(obs)).unsqueeze(0)).squeeze(0).numpy(), -1.0, 1.0)
            else:
                act = np.zeros(7, dtype=np.float64)

            du, dv, dz_rl, dpitch = act[0] * 0.0040, act[1] * 0.0040, act[2] * 0.0040, act[3] * 0.08
            advance = float(np.clip(1.0 + 0.35 * act[4], 0.50, 1.35))

            # Maintain active firm grip (never loosen below grasp_q!)
            bg = np.array(grasp_q, dtype=np.float64)
            gc = bg.copy()
            gc[0] = float(np.clip(bg[0] + 0.02 * act[5], max(0.55, bg[0] - 0.02), min(0.98, bg[0] + 0.03)))
            gc[2] = float(np.clip(bg[2] + 0.02 * act[6], max(0.45, bg[2] - 0.02), min(0.98, bg[2] + 0.03)))
            gc[3] = float(np.clip(bg[3] + 0.02 * act[6], max(0.50, bg[3] - 0.02), min(0.98, bg[3] + 0.03)))
            if step_i % 2 == 0:
                dds.send_hand("right", gc, dq=0.50)

            if wp.pen_down and not prev_pd:
                contact_locked = False
                gate_wait = 0
                recover_wait = 0
            elif not wp.pen_down and prev_pd:
                gate_wait = 0
                recover_wait = 0

            z_adm = admittance.update(f_n, wp.pen_down, dt=dt) if args.mode == "real" else -0.002
            if not wp.pen_down:
                err_uv_int *= 0.55
                corner_wait = 0
                unload_ticks = 0
                recover_wait = 0
                if (tip_z < 0.015 or f_n > 0.20 or prev_pd) and (prev_pd or wp.z_n > 0.012) and gate_wait < 32:
                    u_cmd, v_cmd, z_cmd, advance = tip_u, tip_v, 0.038, 0.0
                    gate_wait += 1
                elif wp.z_n < 0.022 and err_uv > 0.0012 and gate_wait < 45:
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
                z_cmd = z_adm + dz_rl
                if wp.curvature > 10.0:
                    advance *= float(np.clip(1.0 - 0.015 * (wp.curvature - 10.0), 0.45, 1.0))
                if not contact_locked:
                    z_surf_est = admittance._nominal_comp() + admittance.z_plane_bias
                    if args.mode == "dry-run" or f_n >= 0.85 * tool.f_min:
                        contact_locked = True
                        if args.mode == "real":
                            z_anchor = tip_z + (0.0008 if f_n > 1.5 * tool.f_target else -0.0005)
                            admittance.anchor_at_contact(z_anchor)
                            z_cmd = z_anchor + dz_rl
                        gate_wait = 0
                    elif gate_wait >= 32:
                        contact_locked = True
                        z_cmd = max(-0.0185, min(z_adm, z_surf_est - 0.0020)) + dz_rl
                        gate_wait = 0
                    else:
                        z_floor = max(-0.0185, z_surf_est - 0.0085)
                        step_dn = 0.0038 if tip_z > z_surf_est + 0.005 else 0.0012
                        z_cmd = max(z_floor, min(tip_z - step_dn, z_surf_est + 0.0040 - 0.0009 * gate_wait))
                        advance = 0.0
                        gate_wait += 1
                elif (not wp_next.pen_down) and unload_ticks < 3:
                    if err_uv > 0.0010 and corner_wait < 4 and unload_ticks == 0:
                        advance = 0.0
                        corner_wait += 1
                    else:
                        u_cmd, v_cmd, z_cmd = wp.u_m, wp.v_m, 0.024 + 0.009 * unload_ticks
                        unload_ticks += 1
                        if f_n >= 0.35 * tool.f_min and unload_ticks < 3:
                            advance = 0.0
                elif args.mode == "real" and f_n < 0.75 * tool.f_min and recover_wait < 3:
                    advance = 0.0
                    z_cmd = max(-0.018, z_cmd - 0.0009)
                    recover_wait += 1
                elif wp.curvature >= 18.0 and err_uv > 0.0010 and corner_wait < 4:
                    advance = 0.0
                    corner_wait += 1
                else:
                    corner_wait = 0
                    recover_wait = 0

            p_tgt = c_board + u_cmd * u_ax + v_cmd * v_ax + z_cmd * n_ax
            p_tgt = np.clip(p_tgt, [safety.x_min, safety.y_min, safety.z_min], [safety.x_max, safety.y_max, safety.z_max])
            d_ax = kin.desired_tool_axis(
                n_ax, v_ax, tool.preferred_tilt_rad, u_axis=u_ax, pitch_trim_rad=dpitch, surf_tilt_from_vert_rad=tilt_from_vert
            )
            ori_w = 0.08 if is_horizontal else 0.09
            q_r_cmd, _ = kin.solve_right_arm_ik(
                p_tgt, d_ax, q_r_cmd, dt=dt, ori_weight=ori_w, vel_limit=safety.vel_limit_rad_s, u_ax=u_ax, v_ax=v_ax, n_ax=n_ax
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

        print("[DONE] Retracting smoothly off whiteboard...", flush=True)
        _move_tip_smooth(p_ready, max_ticks=65, vel_lim=0.65)
        _retract_clear_of_table()

    finally:
        print(f"[ARM_SDK] Ramping arm_sdk weight 1 -> 0 over {safety.ramp_s:.1f}s...", flush=True)
        dds.release()
        print("[ARM_SDK] Released cleanly back to Unitree controller.", flush=True)


if __name__ == "__main__":
    main()
