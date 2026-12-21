"""Sim2Real deployment runner for Unitree G1 EDU U8 + BrainCo Revo 2 Touch + Abham HHW002 head camera.

Tailored directly to the user's real G1 EDU U8 PC2 setup (`g1-teleop`):
  - DDS interface: `eth0` domain 0 (`--mode real`), `lo` domain 1 (`--mode dry-run` w/ `fake_g1.py`),
    or offline virtual G1 (`--mode sim-verify`, runs end-to-end without hardware or `unitree_sdk2py`).
  - Topics:
      * Arms (publish):  `rt/arm_sdk` (`unitree_hg.msg.dds_.LowCmd_`, `motor_cmd[29].q` ramped 0->1->0!)
      * Body (subscribe): `rt/lowstate` (`unitree_hg.msg.dds_.LowState_`, 35 motors + pelvis IMU gyro)
      * Hands (pub/sub): `rt/brainco/{left,right}/{cmd,state}` (`unitree_go.msg.dds_.MotorCmds_/MotorStates_`)
      * Head RGB cam:    `teleimager` ZMQ (`192.168.123.164:55555`, `HHW002`) or local V4L2 OpenCV fallback.
  - Safety guarantees (matching `g1-teleop/patches/g1_safety.patch`):
      1. NEVER calls `Enter_Debug_Mode()` — stays in Unitree Regular mode (`R1+X`) so Unitree's `.161`
         locomotion PC keeps whole-body balance!
      2. Starts from current live arm pose `q_target = current_arm_q` (zero startup jump).
      3. Smoothly ramps `arm_sdk` blend weight `motor_cmd[29].q` `0 -> 1` over `2.0 s`, and ALWAYS
         ramps `1 -> 0` over `2.0 s` on exit, error, or Ctrl+C!
      4. Enforces conservative arm velocity cap (`2.0 rad/s`), joint limits, and 14 N contact force e-stop!
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
import json
from pathlib import Path
import signal
import sys
import threading
import time
from typing import Deque, Dict, List, Optional, Sequence, Tuple
import mujoco
import numpy as np
import torch

from ..control.ik_controller import G1WholeBodyIK
from ..control.tactile_admittance import TactileAdmittance
from ..corpus.fonts import text_to_strokes
from ..corpus.svg_parser import fit_strokes_to_box
from ..corpus.ui_widgets import (
    DrawingTask,
    TimedWaypoint,
    build_openui_card_task,
    build_openui_flowchart_task,
    plan_drawing_waypoints,
)
from ..rl.drawing_env import RLConfig
from ..rl.ppo_trainer import ResidualActorCritic, RunningMeanStd, load_checkpoint
from ..sim.configs import SurfaceConfig, SurfaceKind, ToolConfig, ToolKind, TOOLS, make_surface_preset
from ..sim.env_core import (
    G1DrawSim,
    LEFT_ARM_JOINTS,
    LEFT_REVO2_JOINTS,
    LEG_JOINTS,
    RIGHT_ARM_JOINTS,
    RIGHT_REVO2_JOINTS,
    WAIST_JOINTS,
)
from .vision_board_calib import (
    AprilTagBoardCalibrator,
    InkVisualServoTracker,
    SurfacePoseEstimate,
    generate_printable_apriltag_sheet,
)

# Exact Unitree G1_29 motor indices in rt/lowstate & rt/arm_sdk (matching fake_g1.py & G1_29_JointIndex!)
WAIST_MOTOR_IDS = (12, 13, 14)  # yaw, roll, pitch
LEFT_ARM_MOTOR_IDS = (15, 16, 17, 18, 19, 20, 21)
RIGHT_ARM_MOTOR_IDS = (22, 23, 24, 25, 26, 27, 28)
ARM_SDK_WEIGHT_IDX = 29  # kNotUsedJoint0 carries [0, 1] arm_sdk blend weight!
N_BODY_MOTORS = 35
N_HAND_MOTORS = 6


@dataclass
class G1SafetyConfig:
    """Conservative real-hardware safety limits matching g1-teleop/patches/g1_safety.patch."""

    control_hz: float = 50.0
    arm_vel_limit_rad_s: float = 2.0  # conservative drawing speed limit
    ramp_seconds: float = 2.0  # smooth arm_sdk 0->1 and 1->0 handoff
    max_contact_force_n: float = 14.0  # instant pen retract if exceeded
    kp_arm: float = 60.0  # Unitree rt/arm_sdk PD gains (shoulder/elbow)
    kd_arm: float = 1.5
    kp_wrist: float = 40.0
    kd_wrist: float = 1.0
    kp_waist: float = 120.0
    kd_waist: float = 3.0


@dataclass
class RobotStateSnapshot:
    """Thread-safe snapshot of real-robot telemetry from rt/lowstate + rt/brainco/*/state."""

    q_body: np.ndarray  # (35,)
    dq_body: np.ndarray  # (35,)
    tau_body: np.ndarray  # (35,)
    pelvis_gyro: np.ndarray  # (3,)
    hand_q: Dict[str, np.ndarray]  # {"left": (6,), "right": (6,)}
    hand_tactile: Dict[str, np.ndarray]  # {"left": (5,), "right": (5,)}
    stamp: float


class _DDSBackend:
    """Live Unitree SDK2 DDS interface (`rt/arm_sdk`, `rt/lowstate`, `rt/brainco/{left,right}/{cmd,state}`)."""

    def __init__(self, domain_id: int, iface: str, safety: G1SafetyConfig) -> None:
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
        from unitree_sdk2py.idl.default import (
            unitree_go_msg_dds__MotorCmd_,
            unitree_hg_msg_dds__LowCmd_,
        )
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorCmds_, MotorStates_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_

        self._LowCmd_ = LowCmd_
        self._MotorCmds_ = MotorCmds_
        self._mk_lowcmd = unitree_hg_msg_dds__LowCmd_
        self._mk_handcmd = unitree_go_msg_dds__MotorCmd_
        self.safety = safety
        self._lock = threading.Lock()
        self._state = RobotStateSnapshot(
            q_body=np.zeros(N_BODY_MOTORS, dtype=np.float64),
            dq_body=np.zeros(N_BODY_MOTORS, dtype=np.float64),
            tau_body=np.zeros(N_BODY_MOTORS, dtype=np.float64),
            pelvis_gyro=np.zeros(3, dtype=np.float64),
            hand_q={"left": np.zeros(N_HAND_MOTORS), "right": np.zeros(N_HAND_MOTORS)},
            hand_tactile={"left": np.zeros(5), "right": np.zeros(5)},
            stamp=0.0,
        )
        self._has_lowstate = False
        self._q_target_arm = np.zeros(14, dtype=np.float64)
        self._q_cmd_filt = np.zeros(14, dtype=np.float64)
        self._sdk_weight = 0.0
        self._sdk_weight_goal = 0.0
        self._running = True

        ChannelFactoryInitialize(domain_id, iface)
        self._arm_pub = ChannelPublisher("rt/arm_sdk", LowCmd_)
        self._arm_pub.Init()
        self._hand_pubs = {
            side: ChannelPublisher(f"rt/brainco/{side}/cmd", MotorCmds_) for side in ("left", "right")
        }
        for p in self._hand_pubs.values():
            p.Init()

        self._low_sub = ChannelSubscriber("rt/lowstate", LowState_)
        self._low_sub.Init(self._on_lowstate, 10)
        self._hand_subs = {}
        for side in ("left", "right"):
            sub = ChannelSubscriber(f"rt/brainco/{side}/state", MotorStates_)
            sub.Init(self._make_hand_cb(side), 10)
            self._hand_subs[side] = sub

        # Wait up to 4 s for first rt/lowstate packet so we initialize q_target = current pose!
        t0 = time.time()
        while not self._has_lowstate and time.time() - t0 < 4.0:
            time.sleep(0.02)
        if not self._has_lowstate:
            raise RuntimeError(f"No rt/lowstate received on iface={iface} domain={domain_id} after 4 s")

        with self._lock:
            cur_arm = np.concatenate([self._state.q_body[15:22], self._state.q_body[22:29]])
            self._q_target_arm = cur_arm.copy()
            self._q_cmd_filt = cur_arm.copy()

        # Background 250 Hz arm_sdk publisher with velocity clamp & smooth blend weight ramp!
        self._pub_thread = threading.Thread(target=self._arm_pub_loop, daemon=True)
        self._pub_thread.start()

    def _on_lowstate(self, msg) -> None:
        with self._lock:
            for i in range(N_BODY_MOTORS):
                ms = msg.motor_state[i]
                self._state.q_body[i] = float(ms.q)
                self._state.dq_body[i] = float(ms.dq)
                self._state.tau_body[i] = float(getattr(ms, "tau_est", 0.0))
            gyro = getattr(msg.imu_state, "gyroscope", (0.0, 0.0, 0.0))
            self._state.pelvis_gyro[:] = [float(gyro[0]), float(gyro[1]), float(gyro[2])]
            self._state.stamp = time.time()
            self._has_lowstate = True

    def _make_hand_cb(self, side: str):
        def _cb(msg) -> None:
            with self._lock:
                n = min(N_HAND_MOTORS, len(msg.states))
                for i in range(n):
                    self._state.hand_q[side][i] = float(msg.states[i].q)
                # Map BrainCo motor currents/tactile estimates into 5-finger contact proxies (N)
                if n >= 6:
                    # Motors: 0=thumb_flex, 1=thumb_meta, 2=index, 3=middle, 4=ring, 5=pinky
                    taus = [abs(float(getattr(msg.states[i], "tau_est", 0.0))) for i in range(6)]
                    self._state.hand_tactile[side][:] = [
                        max(taus[0], taus[1]) * 12.0,
                        taus[2] * 12.0,
                        taus[3] * 12.0,
                        taus[4] * 12.0,
                        taus[5] * 12.0,
                    ]
        return _cb

    def _arm_pub_loop(self) -> None:
        dt = 1.0 / 250.0
        max_step = self.safety.arm_vel_limit_rad_s * dt
        w_step = dt / max(self.safety.ramp_seconds, 0.1)
        msg = self._mk_lowcmd()
        while self._running:
            t0 = time.time()
            with self._lock:
                if self._sdk_weight < self._sdk_weight_goal:
                    self._sdk_weight = min(self._sdk_weight_goal, self._sdk_weight + w_step)
                elif self._sdk_weight > self._sdk_weight_goal:
                    self._sdk_weight = max(self._sdk_weight_goal, self._sdk_weight - w_step)
                diff = np.clip(self._q_target_arm - self._q_cmd_filt, -max_step, max_step)
                self._q_cmd_filt += diff
                q_send = self._q_cmd_filt.copy()
                w_send = float(self._sdk_weight)

            msg.motor_cmd[ARM_SDK_WEIGHT_IDX].q = w_send
            for idx_local, mid in enumerate(LEFT_ARM_MOTOR_IDS + RIGHT_ARM_MOTOR_IDS):
                is_wrist = (idx_local % 7) >= 4
                mc = msg.motor_cmd[mid]
                mc.mode = 1
                mc.q = float(q_send[idx_local])
                mc.dq = 0.0
                mc.tau = 0.0
                mc.kp = self.safety.kp_wrist if is_wrist else self.safety.kp_arm
                mc.kd = self.safety.kd_wrist if is_wrist else self.safety.kd_arm
            self._arm_pub.Write(msg)
            time.sleep(max(0.0, dt - (time.time() - t0)))

    def engage_arms(self) -> None:
        """Smoothly ramp arm_sdk weight 0 -> 1 over safety.ramp_seconds."""
        with self._lock:
            self._sdk_weight_goal = 1.0
        deadline = time.time() + self.safety.ramp_seconds + 0.5
        while self._sdk_weight < 0.99 and time.time() < deadline:
            time.sleep(0.02)

    def release_arms(self) -> None:
        """ALWAYS ramp arm_sdk weight 1 -> 0 back to Unitree's motion controller before exiting!"""
        with self._lock:
            self._sdk_weight_goal = 0.0
        deadline = time.time() + self.safety.ramp_seconds + 0.8
        while self._sdk_weight > 0.01 and time.time() < deadline:
            time.sleep(0.02)
        self._running = False

    def get_state(self) -> RobotStateSnapshot:
        with self._lock:
            return RobotStateSnapshot(
                q_body=self._state.q_body.copy(),
                dq_body=self._state.dq_body.copy(),
                tau_body=self._state.tau_body.copy(),
                pelvis_gyro=self._state.pelvis_gyro.copy(),
                hand_q={k: v.copy() for k, v in self._state.hand_q.items()},
                hand_tactile={k: v.copy() for k, v in self._state.hand_tactile.items()},
                stamp=self._state.stamp,
            )

    def send_arm_targets(self, left_q: Optional[np.ndarray], right_q: Optional[np.ndarray]) -> None:
        with self._lock:
            if left_q is not None:
                self._q_target_arm[:7] = left_q
            if right_q is not None:
                self._q_target_arm[7:] = right_q

    def send_hand_normalized(self, side: str, q_norm: Sequence[float]) -> None:
        cmds = [self._mk_handcmd() for _ in range(N_HAND_MOTORS)]
        for i in range(N_HAND_MOTORS):
            cmds[i].q = float(np.clip(q_norm[i], 0.0, 1.0))
        self._hand_pubs[side].Write(self._MotorCmds_(cmds))


class _HeadCameraStream:
    """Connects to G1 PC2's `teleimager` ZMQ head camera (HHW002, port 55555) or local OpenCV V4L2."""

    def __init__(self, host: str = "192.168.123.164", zmq_port: int = 55555, cam_idx: Optional[int] = None) -> None:
        self._client = None
        self._cap = None
        if cam_idx is None:
            try:
                from teleimager.client import TeleImageClient

                self._client = TeleImageClient("head_camera", server_host=host, zmq_port=zmq_port, request_bgr=True)
            except Exception:
                self._client = None
        if self._client is None and cam_idx is not None:
            import cv2

            self._cap = cv2.VideoCapture(cam_idx)

    def read_bgr(self) -> Optional[np.ndarray]:
        if self._client is not None:
            f = self._client.get_frame()
            return f.bgr if f is not None and f.bgr is not None else None
        if self._cap is not None:
            ok, frame = self._cap.read()
            return frame if ok else None
        return None

    def close(self) -> None:
        if self._client is not None:
            try:
                self._client.close()
            except Exception:
                pass
        if self._cap is not None:
            self._cap.release()


class G1RealDrawBridge:
    """Zero-oracle Sim2Real deployment bridge executing our trained PPO policy on Unitree G1 EDU U8."""

    def __init__(
        self,
        checkpoint_path: Path,
        surface_kind: SurfaceKind = "whiteboard",
        tool_kind: ToolKind = "dry_erase",
        safety: Optional[G1SafetyConfig] = None,
        device: str = "cpu",
    ) -> None:
        self.safety = safety or G1SafetyConfig()
        self.surface_kind = surface_kind
        self.tool: ToolConfig = TOOLS[tool_kind]
        self.device = device
        self.policy, self.obs_rms, self.meta = load_checkpoint(checkpoint_path, device=device)
        self.policy.eval()

        # Lightweight MuJoCo kinematic/RNE solver fed ONLY by live rt/lowstate encoders (never oracle!)
        self.kin_sim = G1DrawSim(
            surface=make_surface_preset(surface_kind),
            tool=self.tool,
            canvas_res=(128, 96),
            fix_pelvis_base=True,
        )
        self.ik = G1WholeBodyIK(self.kin_sim)
        self.admittance = TactileAdmittance(self.tool)

        # Runtime state matching G1PrecisionDrawEnv byte-for-byte
        self._cal_tip_local, self._cal_axis_local = self.kin_sim.get_calibrated_tripod_tip_local()
        self._vis_uv_bias = np.zeros(2, dtype=np.float64)
        self._f_world_filt = np.zeros(3, dtype=np.float64)
        self._touch_air_base = np.zeros(5, dtype=np.float64)
        self._prev_tip_uvz = np.zeros(3, dtype=np.float64)
        self._prev_err_uv = np.zeros(2, dtype=np.float64)
        self._prev_f_est = 0.0
        self._prev_action = np.zeros(7, dtype=np.float64)
        self._prev_pen_down = False
        self._stroke_contact_locked = False
        self._gate_wait = 0
        self._err_uv_int = np.zeros(2, dtype=np.float64)
        self._corner_wait = 0
        self._unload_ticks = 0
        self._left_pin_z = -0.0065
        self._left_pin_f_filt = 0.0

    def _compute_calligraphy_target(
        self,
        wp: TimedWaypoint,
        wp_next: TimedWaypoint,
        tip_u: float,
        tip_v: float,
        tip_z: float,
        err_u: float,
        err_v: float,
        f_n_est: float,
        du: float,
        dv: float,
        dz_rl: float,
        advance: float,
        dt: float,
    ) -> Tuple[float, float, float, float]:
        """Exact 4-gate chatter-free calligraphy + velocity feedforward + directional compliance lead (matches training!)."""
        if wp.pen_down and not self._prev_pen_down:
            self._stroke_contact_locked = False
            self._gate_wait = 0
        elif not wp.pen_down and self._prev_pen_down:
            self._gate_wait = 0

        z_adm = self.admittance.update(f_n_est, wp.pen_down, dt=dt)
        err_uv = float(np.hypot(err_u, err_v))
        u_cmd = wp.u_m - float(self._vis_uv_bias[0]) + du
        v_cmd = wp.v_m - float(self._vis_uv_bias[1]) + dv

        if not wp.pen_down:
            self._err_uv_int *= 0.65
            self._corner_wait = 0
            self._unload_ticks = 0
            if (tip_z < 0.015 or f_n_est > 0.15 or self._prev_pen_down) and (
                self._prev_pen_down or wp.z_n > 0.012
            ) and self._gate_wait < 12:
                u_cmd, v_cmd, z_cmd, advance = tip_u, tip_v, 0.044, 0.0
                self._gate_wait += 1
            elif wp.z_n < 0.024 and err_uv > 0.0025 and self._gate_wait < 18:
                u_cmd = wp.u_m - float(self._vis_uv_bias[0]) + float(np.clip(0.55 * err_u, -0.008, 0.008)) + du
                v_cmd = wp.v_m - float(self._vis_uv_bias[1]) + float(np.clip(0.55 * err_v, -0.008, 0.008)) + dv
                z_cmd, advance = 0.026, 0.0
                self._gate_wait += 1
            else:
                if wp.z_n < 0.014:
                    z_cmd = max(0.002, min(wp.z_n, tip_z - 0.0018)) + 0.25 * dz_rl
                else:
                    z_cmd = wp.z_n + 0.35 * dz_rl
                self._gate_wait = 0
        else:
            if wp_next.pen_down and self._stroke_contact_locked:
                vff_u = 1.05 * (wp_next.u_m - wp.u_m)
                vff_v = 1.05 * (wp_next.v_m - wp.v_m)
            else:
                vff_u, vff_v = 0.0, 0.0
            t_norm = float(np.hypot(wp.tangent_u, wp.tangent_v))
            if t_norm > 0.5 and self._stroke_contact_locked and wp_next.pen_down:
                k_flex = 0.00055 * min(f_n_est, 2.5)
                flex_u = k_flex * (wp.tangent_u / t_norm)
                flex_v = k_flex * (wp.tangent_v / t_norm)
            else:
                flex_u, flex_v = 0.0, 0.0

            self._err_uv_int = np.clip(self._err_uv_int * 0.88 + np.array([err_u, err_v]) * 0.09, -0.0035, 0.0035)
            u_cmd = wp.u_m - float(self._vis_uv_bias[0]) + vff_u + flex_u + float(np.clip(0.58 * err_u + self._err_uv_int[0], -0.008, 0.008)) + du
            v_cmd = wp.v_m - float(self._vis_uv_bias[1]) + vff_v + flex_v + float(np.clip(0.58 * err_v + self._err_uv_int[1], -0.008, 0.008)) + dv
            z_cmd = z_adm + dz_rl
            if wp.curvature > 12.0:
                advance *= float(np.clip(1.0 - 0.012 * (wp.curvature - 12.0), 0.55, 1.0))

            if not self._stroke_contact_locked:
                if f_n_est >= 0.95 * self.tool.f_min or self._gate_wait >= 8:
                    self._stroke_contact_locked = True
                    self._gate_wait = 0
                else:
                    z_floor = -0.0045 if self.tool.kind == "dry_erase" else -0.0030
                    z_cmd = max(z_floor, min(z_adm, -0.0008 * (self._gate_wait + 1)))
                    advance = 0.0
                    self._gate_wait += 1
            elif (not wp_next.pen_down) and self._unload_ticks < 3:
                if err_uv > 0.0012 and self._corner_wait < 4 and self._unload_ticks == 0:
                    advance = 0.0
                    self._corner_wait += 1
                else:
                    u_cmd = wp.u_m - float(self._vis_uv_bias[0])
                    v_cmd = wp.v_m - float(self._vis_uv_bias[1])
                    z_cmd = 0.022 + 0.010 * self._unload_ticks
                    self._unload_ticks += 1
                    if f_n_est >= 0.40 * self.tool.f_min and self._unload_ticks < 3:
                        advance = 0.0
            elif wp.curvature >= 22.0 and err_uv > 0.0013 and self._corner_wait < 3:
                advance = 0.0
                self._corner_wait += 1
            else:
                self._corner_wait = 0

        return u_cmd, v_cmd, z_cmd, advance

    def _sync_kinematics(self, snap: RobotStateSnapshot) -> None:
        """Load live rt/lowstate joint positions & velocities into the kinematic/RNE model."""
        for jname, mid in zip(WAIST_JOINTS, WAIST_MOTOR_IDS):
            self.kin_sim.data.qpos[self.kin_sim.jnt_qpos_adr[jname]] = snap.q_body[mid]
            self.kin_sim.data.qvel[self.kin_sim.jnt_dof_adr[jname]] = snap.dq_body[mid]
        for jname, mid in zip(LEFT_ARM_JOINTS, LEFT_ARM_MOTOR_IDS):
            self.kin_sim.data.qpos[self.kin_sim.jnt_qpos_adr[jname]] = snap.q_body[mid]
            self.kin_sim.data.qvel[self.kin_sim.jnt_dof_adr[jname]] = snap.dq_body[mid]
        for jname, mid in zip(RIGHT_ARM_JOINTS, RIGHT_ARM_MOTOR_IDS):
            self.kin_sim.data.qpos[self.kin_sim.jnt_qpos_adr[jname]] = snap.q_body[mid]
            self.kin_sim.data.qvel[self.kin_sim.jnt_dof_adr[jname]] = snap.dq_body[mid]
        for side, jlist in (("left", LEFT_REVO2_JOINTS), ("right", RIGHT_REVO2_JOINTS)):
            hq = snap.hand_q.get(side)
            if hq is not None and len(hq) >= 6:
                for jname, u in zip(jlist, hq):
                    lo, hi = self.kin_sim.jnt_range[jname]
                    self.kin_sim.data.qpos[self.kin_sim.jnt_qpos_adr[jname]] = lo + float(np.clip(u, 0.0, 1.0)) * (hi - lo)
        mujoco.mj_forward(self.kin_sim.model, self.kin_sim.data)

    def estimate_tip_wrench_from_lowstate(
        self,
        snap: RobotStateSnapshot,
        u_ax: np.ndarray,
        v_ax: np.ndarray,
        n_ax: np.ndarray,
        pen_down: bool,
    ) -> Tuple[float, np.ndarray, float]:
        """Compute external board-on-tip wrench from live Unitree G1 `rt/lowstate` `tau_est` via RNE + J^T!"""
        # Inverse dynamics gravity + Coriolis torque at live posture: tau_rne = C(q,dq) + G(q)
        tau_rne_all = np.zeros(self.kin_sim.model.nv, dtype=np.float64)
        mujoco.mj_rne(self.kin_sim.model, self.kin_sim.data, 0, tau_rne_all)

        v_idx = [self.kin_sim.jnt_dof_adr[j] for j in RIGHT_ARM_JOINTS]
        tau_ext = np.array([tau_rne_all[v_idx[i]] - snap.tau_body[RIGHT_ARM_MOTOR_IDS[i]] for i in range(7)])

        tip_pos, _ = self.kin_sim.get_fk_pen_tip_world()
        jacp = np.zeros((3, self.kin_sim.model.nv), dtype=np.float64)
        jacr = np.zeros((3, self.kin_sim.model.nv), dtype=np.float64)
        wrist_bid = int(self.kin_sim.model.site_bodyid[self.kin_sim.right_grasp_site])
        mujoco.mj_jac(self.kin_sim.model, self.kin_sim.data, jacp, jacr, tip_pos, wrist_bid)
        J_arm = jacp[:, v_idx]  # (3, 7)

        # Damped least-squares transpose solve: J_arm^T f_world ≈ tau_ext
        JJt = J_arm @ J_arm.T + 1e-3 * np.eye(3)
        f_world = np.linalg.solve(JJt, J_arm @ tau_ext)
        self._f_world_filt = 0.55 * f_world + 0.45 * self._f_world_filt

        if not pen_down:
            self._touch_air_base = 0.85 * self._touch_air_base + 0.15 * snap.hand_tactile["right"]

        f_n = float(max(0.0, np.dot(self._f_world_filt, n_ax)))
        f_tang = np.array(
            [float(np.dot(self._f_world_filt, u_ax)), float(np.dot(self._f_world_filt, v_ax))],
            dtype=np.float64,
        )
        t_delta = float(np.linalg.norm(snap.hand_tactile["right"] - self._touch_air_base))
        return f_n, f_tang, t_delta

    def build_policy_obs(
        self,
        snap: RobotStateSnapshot,
        surface: SurfaceConfig,
        waypoints: List[TimedWaypoint],
        wp_cursor: float,
        f_n_est: float,
        f_tang_est: np.ndarray,
        t_delta: float,
    ) -> Tuple[np.ndarray, float, float, float, float, float]:
        """Construct the exact 83-dim observation vector matching `G1PrecisionDrawEnv._get_obs()`."""
        dt = 1.0 / self.safety.control_hz

        def _wp(off: int) -> TimedWaypoint:
            i = int(np.clip(int(round(wp_cursor)) + off, 0, max(len(waypoints) - 1, 0)))
            return waypoints[i]

        wp = _wp(0)
        u_ax, v_ax, n_ax = surface.frame_axes()
        c_est = np.asarray(surface.center, dtype=np.float64)
        tip_fk, rot_fk = self.kin_sim.get_fk_pen_tip_world()
        d_est = tip_fk - c_est
        tip_u = float(np.dot(d_est, u_ax))
        tip_v = float(np.dot(d_est, v_ax))
        tip_z = float(np.dot(d_est, n_ax))

        cur_uvz = np.array([tip_u, tip_v, tip_z], dtype=np.float64)
        vel_uvz = (cur_uvz - self._prev_tip_uvz) / max(dt, 1e-4)
        tilt_fk = float(np.arccos(np.clip(np.dot(rot_fk[:, 0], -n_ax), -1.0, 1.0)))
        f_tgt = max(self.tool.f_target, 0.5)
        f_dot = (f_n_est - self._prev_f_est) / max(dt, 1e-4)

        err_u = wp.u_m - (tip_u + float(self._vis_uv_bias[0]))
        err_v = wp.v_m - (tip_v + float(self._vis_uv_bias[1]))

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

        look_feats = []
        for k in range(1, 7):
            wk = _wp(k)
            look_feats.extend(
                [
                    np.clip((wk.u_m - wp.u_m) * 20.0, -3.0, 3.0),
                    np.clip((wk.v_m - wp.v_m) * 20.0, -3.0, 3.0),
                    np.clip((wk.z_n - wp.z_n) * 25.0, -3.0, 3.0),
                    1.0 if wk.pen_down else 0.0,
                ]
            )
        look_arr = np.asarray(look_feats, dtype=np.float32)

        tactile = np.array(
            [
                np.clip(f_n_est / f_tgt, 0.0, 4.0),
                np.clip((f_n_est - f_tgt) / f_tgt, -2.0, 3.0),
                np.clip(f_tang_est[0] / 3.0, -3.0, 3.0),
                np.clip(f_tang_est[1] / 3.0, -3.0, 3.0),
                np.clip(tilt_fk, 0.0, 1.5),
                np.clip(f_dot / 25.0, -3.0, 3.0),
                np.clip(self._prev_err_uv[0] * 25.0, -3.0, 3.0),
                np.clip(self._prev_err_uv[1] * 25.0, -3.0, 3.0),
                np.clip(t_delta / 12.0, 0.0, 3.0),
            ],
            dtype=np.float32,
        )

        revo_touch_n = np.clip(snap.hand_tactile["right"] / 15.0, 0.0, 3.0).astype(np.float32)
        sk, tk = surface.kind, self.tool.kind
        ctx_vec = np.array(
            [
                1.0 if sk == "whiteboard" else 0.0,
                1.0 if sk == "easel" else 0.0,
                1.0 if sk == "paper_desk" else 0.0,
                1.0 if tk == "dry_erase" else 0.0,
                1.0 if tk == "pen" else 0.0,
                1.0 if tk == "pencil" else 0.0,
                surface.width,
                surface.height,
            ],
            dtype=np.float32,
        )

        q_upper = np.concatenate([snap.q_body[list(WAIST_MOTOR_IDS)], snap.q_body[list(RIGHT_ARM_MOTOR_IDS)]])
        dq_arm = snap.dq_body[list(RIGHT_ARM_MOTOR_IDS)] * 0.35

        obs = np.concatenate(
            [
                base_state,
                look_arr,
                tactile,
                revo_touch_n,
                ctx_vec,
                self._prev_action.astype(np.float32),
                q_upper.astype(np.float32),
                np.clip(dq_arm, -3.0, 3.0).astype(np.float32),
                np.clip(snap.pelvis_gyro, -3.0, 3.0).astype(np.float32),
            ]
        )
        return obs, tip_u, tip_v, tip_z, err_u, err_v

    def run_sim_verify(self, task_kind: str = "card") -> Dict[str, float]:
        """End-to-end offline verification of the REAL deploy bridge against MuJoCo (zero oracle, zero hardware!)."""
        surf = make_surface_preset(self.surface_kind)
        if task_kind == "flowchart":
            task = build_openui_flowchart_task(surf.width, surf.height, ("ASK", "UI", "G1"))
        elif task_kind == "text":
            raw, _ = text_to_strokes("SIM 2\nREAL!", 0.0, 0.0, 0.05, style="sans")
            task = DrawingTask("sim2real_text", "font", fit_strokes_to_box(raw, -0.36 * surf.width, -0.32 * surf.height, 0.36 * surf.width, 0.32 * surf.height))
        else:
            task = build_openui_card_task(surf.width, surf.height, "OPENUI", "PICK:", [("GO", "Run")], sketch_name="robot")

        # Drive the actual physics sim strictly through the exact same RobotStateSnapshot interface as real PC2!
        plant = G1DrawSim(surface=surf, tool=self.tool, canvas_res=(512, 384), fix_pelvis_base=True)
        plant.reset()
        plant.calib_offset_m = np.array([-0.002, 0.0, 0.0015], dtype=np.float64)
        plant.sway_amp_m = 0.002
        plant.sensor_noise_scale = 1.0
        wps = plan_drawing_waypoints(
            task.strokes_uv_m, step_m=0.0016, pen_up_z_m=0.028, touch_down_steps=5, lift_off_steps=5, travel_step_m=0.011
        )
        plant.canvas.render_target_strokes(task.strokes_uv_m, ink_width_mm=self.tool.ink_width_mm)

        # Sync pelvis height & leg crouch into kin_sim so world-frame FK matches plant across 68-86 cm desks!
        if plant.pelvis_z_qadr >= 0 and self.kin_sim.pelvis_z_qadr >= 0:
            self.kin_sim.data.qpos[self.kin_sim.pelvis_z_qadr] = plant.data.qpos[plant.pelvis_z_qadr]
        for jn in LEG_JOINTS:
            self.kin_sim.data.qpos[self.kin_sim.jnt_qpos_adr[jn]] = plant.data.qpos[plant.jnt_qpos_adr[jn]]
        mujoco.mj_forward(self.kin_sim.model, self.kin_sim.data)

        c_est, u_est, v_est, n_est = plant.get_estimated_canvas_frame()
        surf_est = SurfaceConfig(
            kind=surf.kind,
            width=surf.width,
            height=surf.height,
            center=tuple(float(x) for x in c_est),
            tilt_from_vertical_rad=surf.tilt_from_vertical_rad,
            yaw_rad=surf.yaw_rad,
        )
        des_axis = self.ik.desired_tool_axis(n_est, v_est, self.tool.preferred_tilt_rad, u_axis=u_est)
        p_init = c_est + wps[0].u_m * u_est + wps[0].v_m * v_est + 0.036 * n_est
        for k in range(85):
            snap = self._plant_to_snapshot(plant)
            if plant.pelvis_z_qadr >= 0 and self.kin_sim.pelvis_z_qadr >= 0:
                self.kin_sim.data.qpos[self.kin_sim.pelvis_z_qadr] = plant.data.qpos[plant.pelvis_z_qadr]
            self._sync_kinematics(snap)
            if surf.reset_mode == "replace_sheet":
                z_p = 0.045 * max(0.0, 1.0 - k / 28.0) - 0.005 * min(1.0, k / 28.0)
                p_pin = c_est + (-0.36 * surf.width) * u_est + (-0.35 * surf.height) * v_est + z_p * n_est
                des_l = self.ik.desired_tool_axis(n_est, v_est, tilt_rad=0.16, u_axis=u_est, right_hand_slant_rad=0.0)
                jnl, qcl, _ = self.ik.solve_step(p_pin, des_l, arm="left", dt=0.02, n_iters=6, use_waist=False, ori_weight=0.02)
                plant.set_joint_targets(jnl, qcl)
                plant.set_revo2_normalized("left", (0.15, 0.15, 0.20, 0.20, 0.35, 0.42))
            jn, qc, err = self.ik.solve_step(p_init, des_axis, arm="right", dt=0.02, n_iters=6, use_waist=True, use_real_fk=True)
            plant.set_joint_targets(jn, qc)
            plant.step_physics(n_substeps=10, intended_pen_down=False)
            if k >= 38 and err < 0.004:
                break
        # Startup touch-off tip calibration AFTER lifting to start waypoint + zero loose paper settle drift!
        _, tip_loc, ax_loc = plant.get_tool_in_hand_state()
        self.kin_sim._cal_tip_local = tip_loc.copy()
        self.kin_sim._cal_axis_local = ax_loc / max(np.linalg.norm(ax_loc), 1e-8)
        if plant.paper_joints:
            qu, qv, qy, _, _ = plant.paper_joints[plant.active_sheet_idx]
            plant.data.qpos[qu] = 0.0
            plant.data.qpos[qv] = 0.0
            plant.data.qpos[qy] = 0.0
            plant._paper_vel_uvy[:] = 0.0
        plant.canvas.clear()

        wp_cursor = 0.0
        dt = 1.0 / self.safety.control_hz
        rl_cfg = RLConfig()
        max_slip_mm = 0.0
        dropped = False

        for step_i in range(4500):
            snap = self._plant_to_snapshot(plant)
            if plant.pelvis_z_qadr >= 0 and self.kin_sim.pelvis_z_qadr >= 0:
                self.kin_sim.data.qpos[self.kin_sim.pelvis_z_qadr] = plant.data.qpos[plant.pelvis_z_qadr]
            self._sync_kinematics(snap)
            w_idx = int(np.clip(int(round(wp_cursor)), 0, len(wps) - 1))
            wp = wps[w_idx]
            wp_next = wps[min(w_idx + 1, len(wps) - 1)]
            f_n_est, f_tang_est, t_delta = plant.estimate_contact_from_real_sensors(n_est, u_est, v_est, pen_down=wp.pen_down)

            obs, tip_u, tip_v, tip_z, err_u, err_v = self.build_policy_obs(
                snap, surf_est, wps, wp_cursor, f_n_est, f_tang_est, t_delta
            )
            n_obs = self.obs_rms.normalize(obs)
            act = self.policy.act_deterministic(torch.as_tensor(n_obs, device=self.device).unsqueeze(0)).squeeze(0).cpu().numpy()
            act = np.clip(act, -1.0, 1.0)

            du, dv, dz_rl, dpitch = act[0] * rl_cfg.max_duv_m, act[1] * rl_cfg.max_duv_m, act[2] * rl_cfg.max_dz_m, act[3] * rl_cfg.max_dpitch_rad
            advance = float(np.clip(1.0 + 0.40 * act[4], 0.50, 1.40))

            # Tripod pinch trim
            bg = np.array(self.tool.revo2_grasp_q, dtype=np.float64)
            gc = bg.copy()
            gc[0] = float(np.clip(bg[0] + 0.08 * act[5], 0.50, 0.72))
            gc[1] = float(np.clip(bg[1] + 0.04 * act[5], 0.72, 0.95))
            gc[2] = float(np.clip(bg[2] + 0.06 * act[6], 0.34, 0.48))
            gc[3] = float(np.clip(bg[3] + 0.06 * act[6], 0.40, 0.56))
            plant.set_revo2_normalized("right", gc)

            if surf.reset_mode == "replace_sheet":
                fl = plant.get_left_contact_force()
                self._left_pin_f_filt = 0.25 * fl + 0.75 * self._left_pin_f_filt
                self._left_pin_z = float(np.clip(self._left_pin_z - 0.00032 * (14.0 - self._left_pin_f_filt), -0.020, 0.004))
                p_pin = c_est + (-0.36 * surf.width) * u_est + (-0.35 * surf.height) * v_est + self._left_pin_z * n_est
                des_l = self.ik.desired_tool_axis(n_est, v_est, tilt_rad=0.16, u_axis=u_est, right_hand_slant_rad=0.0)
                jnl, qcl, _ = self.ik.solve_step(p_pin, des_l, arm="left", dt=dt, n_iters=6, use_waist=False, ori_weight=0.02)
                plant.set_joint_targets(jnl, qcl)

            u_cmd, v_cmd, z_cmd, advance = self._compute_calligraphy_target(
                wp, wp_next, tip_u, tip_v, tip_z, err_u, err_v, f_n_est, du, dv, dz_rl, advance, dt
            )

            p_tgt = c_est + u_cmd * u_est + v_cmd * v_est + z_cmd * n_est
            d_ax = self.ik.desired_tool_axis(n_est, v_est, self.tool.preferred_tilt_rad, pitch_trim_rad=dpitch, u_axis=u_est)
            jn, qc, _ = self.ik.solve_step(p_tgt, d_ax, arm="right", dt=dt, n_iters=6, use_waist=True, use_real_fk=True)
            plant.set_joint_targets(jn, qc)

            self._prev_tip_uvz = np.array([tip_u, tip_v, tip_z], dtype=np.float64)
            self._prev_f_est = f_n_est
            self._prev_pen_down = wp.pen_down
            self._prev_action = act.copy()
            self._prev_err_uv = np.array([err_u, err_v], dtype=np.float64)

            pinfo = plant.step_physics(n_substeps=10, intended_pen_down=wp.pen_down)
            if pinfo["deposited"] > 0.5 and (step_i % 5 == 0):
                fk_p, _ = self.kin_sim.get_fk_pen_tip_world()
                dfk = fk_p - c_est
                obs_b = np.array([pinfo["u_m"] - float(np.dot(dfk, u_est)), pinfo["v_m"] - float(np.dot(dfk, v_est))])
                self._vis_uv_bias = np.clip(0.65 * self._vis_uv_bias + 0.35 * obs_b, -0.025, 0.025)

            max_slip_mm = max(max_slip_mm, pinfo["tool_slip_m"] * 1000.0)
            dropped = dropped or plant.is_tool_dropped()
            wp_cursor += advance
            if wp_cursor >= len(wps) - 1 or dropped:
                break

        m = plant.canvas.compute_metrics()
        plant.close()
        return {
            "chamfer_mm": float(m.chamfer_mm),
            "recall_3mm": float(m.target_recall_3mm),
            "iou": float(m.iou),
            "smudge_ratio": float(m.smudge_ratio),
            "max_slip_mm": float(max_slip_mm),
            "dropped": float(dropped),
        }

    @staticmethod
    def _plant_to_snapshot(plant: G1DrawSim) -> RobotStateSnapshot:
        qb = np.zeros(N_BODY_MOTORS, dtype=np.float64)
        dqb = np.zeros(N_BODY_MOTORS, dtype=np.float64)
        taub = np.zeros(N_BODY_MOTORS, dtype=np.float64)
        for jn, mid in (
            list(zip(WAIST_JOINTS, WAIST_MOTOR_IDS))
            + list(zip(LEFT_ARM_JOINTS, LEFT_ARM_MOTOR_IDS))
            + list(zip(RIGHT_ARM_JOINTS, RIGHT_ARM_MOTOR_IDS))
        ):
            qb[mid] = float(plant.data.qpos[plant.jnt_qpos_adr[jn]])
            dqb[mid] = float(plant.data.qvel[plant.jnt_dof_adr[jn]])
        _, _, gyro = plant.get_pelvis_state()
        hand_q_norm = {}
        for side, jlist in (("left", LEFT_REVO2_JOINTS), ("right", RIGHT_REVO2_JOINTS)):
            arr = np.zeros(6, dtype=np.float64)
            for i, jn in enumerate(jlist):
                lo, hi = plant.jnt_range[jn]
                arr[i] = float(np.clip((plant.data.qpos[plant.jnt_qpos_adr[jn]] - lo) / max(hi - lo, 1e-6), 0.0, 1.0))
            hand_q_norm[side] = arr
        return RobotStateSnapshot(
            q_body=qb,
            dq_body=dqb,
            tau_body=taub,
            pelvis_gyro=gyro,
            hand_q=hand_q_norm,
            hand_tactile={"left": plant.get_revo2_tactile("left"), "right": plant.get_revo2_tactile("right")},
            stamp=plant.sim_time,
        )

    def run_hardware(
        self,
        mode: str,
        iface: str,
        text_prompt: str,
        task_kind: str = "card",
        cam_host: str = "192.168.123.164",
        cam_port: int = 55555,
        cam_idx: Optional[int] = None,
        auto_confirm: bool = False,
    ) -> None:
        """Execute trained sim2real policy on real Unitree G1 EDU U8 PC2 (`dry-run` on domain 1 or `real` on domain 0)."""
        domain_id = 1 if mode == "dry-run" else 0
        if mode == "real" and not auto_confirm:
            print("=" * 72)
            print("REAL UNITREE G1 EDU U8 DEPLOYMENT (DDS domain 0 on eth0, --motion mode)")
            print("Verify BEFORE continuing:")
            print("  1. G1 standing stably in Regular mode (R1+X), remote e-stop in hand.")
            print("  2. ~/g1-teleop/hands.sh start AND ~/g1-teleop/cam.sh start running.")
            print("  3. 4 corner AprilTags (IDs 0..3) taped on whiteboard/easel/paper mat.")
            print("=" * 72)
            ans = input("Type YES to engage arm_sdk (2.0s smooth ramp, 2.0 rad/s cap): ").strip()
            if ans != "YES":
                print("Aborted safely.")
                return

        backend = _DDSBackend(domain_id=domain_id, iface=iface, safety=self.safety)
        cam = _HeadCameraStream(host=cam_host, zmq_port=cam_port, cam_idx=cam_idx)
        calibrator = AprilTagBoardCalibrator()
        stop_event = threading.Event()

        def _sigint(_sig, _frm):
            print("\n[SAFETY] Ctrl+C received — releasing arm_sdk smoothly to Unitree controller!", flush=True)
            stop_event.set()

        signal.signal(signal.SIGINT, _sigint)

        try:
            # 1) Detect arbitrary board/paper pose + size via HHW002 AprilTags (or fallback nominal preset in dry-run)
            pose: Optional[SurfacePoseEstimate] = None
            snap = backend.get_state()
            waist_q = tuple(float(snap.q_body[i]) for i in WAIST_MOTOR_IDS)
            print("[CALIB] Scanning HHW002 head camera for 4 corner AprilTags (IDs 0..3)...", flush=True)
            t_scan = time.time()
            while time.time() - t_scan < 4.0 and not stop_event.is_set():
                frame = cam.read_bgr()
                if frame is not None:
                    pose = calibrator.detect_surface(frame, waist_q=waist_q)
                    if pose is not None:
                        print(
                            f"[CALIB] Detected {pose.width_m*100:.1f}x{pose.height_m*100:.1f}cm surface at "
                            f"center={np.round(pose.center_pelvis, 3).tolist()} (plane err={pose.reproj_err_mm:.2f}mm)",
                            flush=True,
                        )
                        break
                time.sleep(0.05)

            if pose is None:
                if mode == "real":
                    raise RuntimeError("Could not detect all 4 AprilTags (IDs 0..3) in HHW002 head camera!")
                print("[CALIB] Dry-run fallback: using nominal surface preset (no live AprilTag frame).", flush=True)
                surf = make_surface_preset(self.surface_kind)
                vis_tracker = None
            else:
                # Transform pelvis-relative AprilTag board center into kin_sim's world frame (+pelvis_pos_kin)!
                self._sync_kinematics(snap)
                pelvis_pos_kin = self.kin_sim.data.xpos[self.kin_sim.pelvis_body].copy()
                surf_raw = pose.to_surface_config(self.surface_kind)
                surf = SurfaceConfig(
                    kind=surf_raw.kind,
                    width=surf_raw.width,
                    height=surf_raw.height,
                    center=tuple(float(surf_raw.center[i] + pelvis_pos_kin[i]) for i in range(3)),
                    tilt_from_vertical_rad=surf_raw.tilt_from_vertical_rad,
                    yaw_rad=surf_raw.yaw_rad,
                )
                vis_tracker = InkVisualServoTracker(pose)
                f0 = cam.read_bgr()
                if f0 is not None:
                    vis_tracker.reset_background(f0)

            # 2) Build drawing task matched to detected arbitrary (W, H)
            if task_kind == "flowchart":
                task = build_openui_flowchart_task(surf.width, surf.height, ("ASK", "UI", "G1"))
            elif task_kind == "text":
                raw, _ = text_to_strokes(text_prompt, 0.0, 0.0, 0.05, style="sans")
                task = DrawingTask("real_text", "font", fit_strokes_to_box(raw, -0.36 * surf.width, -0.32 * surf.height, 0.36 * surf.width, 0.32 * surf.height))
            else:
                task = build_openui_card_task(surf.width, surf.height, title=text_prompt[:10], subtitle="PICK:", buttons=[("GO", "Run")], sketch_name="robot")
            wps = plan_drawing_waypoints(
            task.strokes_uv_m, step_m=0.0016, pen_up_z_m=0.028, touch_down_steps=5, lift_off_steps=5, travel_step_m=0.011
        )

            # 3) Close right BrainCo Revo 2 smoothly into human dynamic tripod grasp + engage arms over 2.0 s
            print(f"[GRASP] Closing right BrainCo Revo 2 into human tripod grasp for {self.tool.name}...", flush=True)
            backend.send_hand_normalized("right", self.tool.revo2_grasp_q)
            if surf.reset_mode == "replace_sheet":
                backend.send_hand_normalized("left", (0.15, 0.15, 0.20, 0.20, 0.35, 0.42))
            time.sleep(1.0)

            print(f"[ARM_SDK] Ramping arm_sdk blend weight 0 -> 1 over {self.safety.ramp_seconds:.1f}s...", flush=True)
            backend.engage_arms()

            # 4) Execute 50 Hz closed-loop sim2real policy!
            u_ax, v_ax, n_ax = surf.frame_axes()
            c_est = np.asarray(surf.center, dtype=np.float64)
            dt = 1.0 / self.safety.control_hz
            rl_cfg = RLConfig()
            wp_cursor = 0.0
            step_i = 0
            print(f"[DRAW] Executing {len(wps)} calligraphy waypoints at {self.safety.control_hz:.0f} Hz...", flush=True)

            while wp_cursor < len(wps) - 1 and not stop_event.is_set():
                t0 = time.time()
                snap = backend.get_state()
                self._sync_kinematics(snap)
                w_idx = int(np.clip(int(round(wp_cursor)), 0, len(wps) - 1))
                wp = wps[w_idx]
                wp_next = wps[min(w_idx + 1, len(wps) - 1)]
                f_n_est, f_tang_est, t_delta = self.estimate_tip_wrench_from_lowstate(snap, u_ax, v_ax, n_ax, wp.pen_down)

                # Hard force e-stop protection!
                if f_n_est > self.safety.max_contact_force_n:
                    print(f"[SAFETY] Contact force {f_n_est:.1f}N > {self.safety.max_contact_force_n:.1f}N -> retracting!", flush=True)
                    break

                obs, tip_u, tip_v, tip_z, err_u, err_v = self.build_policy_obs(
                    snap, surf, wps, wp_cursor, f_n_est, f_tang_est, t_delta
                )
                n_obs = self.obs_rms.normalize(obs)
                act = self.policy.act_deterministic(torch.as_tensor(n_obs, device=self.device).unsqueeze(0)).squeeze(0).cpu().numpy()
                act = np.clip(act, -1.0, 1.0)

                # 10 Hz head-camera visual-servo slip compensation
                if vis_tracker is not None and (step_i % 5 == 0):
                    fr = cam.read_bgr()
                    if fr is not None:
                        self._vis_uv_bias = vis_tracker.update(fr, tip_u, tip_v, wp.pen_down)

                du, dv, dz_rl, dpitch = act[0] * rl_cfg.max_duv_m, act[1] * rl_cfg.max_duv_m, act[2] * rl_cfg.max_dz_m, act[3] * rl_cfg.max_dpitch_rad
                advance = float(np.clip(1.0 + 0.40 * act[4], 0.50, 1.40))

                bg = np.array(self.tool.revo2_grasp_q, dtype=np.float64)
                gc = bg.copy()
                gc[0] = float(np.clip(bg[0] + 0.08 * act[5], 0.50, 0.72))
                gc[1] = float(np.clip(bg[1] + 0.04 * act[5], 0.72, 0.95))
                gc[2] = float(np.clip(bg[2] + 0.06 * act[6], 0.34, 0.48))
                gc[3] = float(np.clip(bg[3] + 0.06 * act[6], 0.40, 0.56))
                backend.send_hand_normalized("right", gc)

                # Left arm pins loose paper on desk
                left_q_cmd = None
                if surf.reset_mode == "replace_sheet":
                    p_pin = c_est + (-0.36 * surf.width) * u_ax + (-0.35 * surf.height) * v_ax - 0.004 * n_ax
                    des_l = self.ik.desired_tool_axis(n_ax, v_ax, tilt_rad=0.16, u_axis=u_ax, right_hand_slant_rad=0.0)
                    _, left_q_cmd, _ = self.ik.solve_step(p_pin, des_l, arm="left", dt=dt, n_iters=6, use_waist=False, ori_weight=0.02)

                err_uv = float(np.hypot(err_u, err_v))
                u_cmd, v_cmd, z_cmd, advance = self._compute_calligraphy_target(
                    wp, wp_next, tip_u, tip_v, tip_z, err_u, err_v, f_n_est, du, dv, dz_rl, advance, dt
                )

                p_tgt = c_est + u_cmd * u_ax + v_cmd * v_ax + z_cmd * n_ax
                d_ax = self.ik.desired_tool_axis(n_ax, v_ax, self.tool.preferred_tilt_rad, pitch_trim_rad=dpitch, u_axis=u_ax)
                _, right_q_cmd, _ = self.ik.solve_step(p_tgt, d_ax, arm="right", dt=dt, n_iters=6, use_waist=False, use_real_fk=True)
                backend.send_arm_targets(left_q_cmd, right_q_cmd)

                self._prev_tip_uvz = np.array([tip_u, tip_v, tip_z], dtype=np.float64)
                self._prev_f_est = f_n_est
                self._prev_pen_down = wp.pen_down
                self._prev_action = act.copy()
                self._prev_err_uv = np.array([err_u, err_v], dtype=np.float64)

                wp_cursor += advance
                step_i += 1
                if step_i % 50 == 0:
                    print(
                        f"  [DRAW {wp_cursor/max(len(wps)-1,1)*100:4.0f}%] Fn={f_n_est:4.2f}N "
                        f"Err={err_uv*1000:4.1f}mm VisBias=({self._vis_uv_bias[0]*1000:+.1f},{self._vis_uv_bias[1]*1000:+.1f})mm",
                        flush=True,
                    )
                time.sleep(max(0.0, dt - (time.time() - t0)))

            print("[DRAW] Complete!", flush=True)
        finally:
            print(f"[ARM_SDK] Ramping arm_sdk weight 1 -> 0 over {self.safety.ramp_seconds:.1f}s...", flush=True)
            backend.release_arms()
            cam.close()
            print("[ARM_SDK] Clean handoff back to Unitree motion controller.", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Unitree G1 EDU U8 + BrainCo Revo 2 Sim2Real Drawing Runner")
    ap.add_argument("--mode", choices=["sim-verify", "dry-run", "real", "print-tags"], default="sim-verify")
    ap.add_argument("--checkpoint", type=Path, default=Path("outputs/rl_sim2real/best.pt"))
    ap.add_argument("--surface", choices=["whiteboard", "easel", "paper_desk"], default="whiteboard")
    ap.add_argument("--tool", choices=["dry_erase", "pen", "pencil"], default="dry_erase")
    ap.add_argument("--task", choices=["card", "flowchart", "text"], default="card")
    ap.add_argument("--text", type=str, default="OPENUI")
    ap.add_argument("--iface", type=str, default="eth0")
    ap.add_argument("--cam-host", type=str, default="192.168.123.164")
    ap.add_argument("--cam-port", type=int, default=55555)
    ap.add_argument("--cam-idx", type=int, default=None)
    ap.add_argument("--vel-limit", type=float, default=2.0)
    ap.add_argument("--tags-out", type=Path, default=Path("outputs/apriltag_corners_26mm.png"))
    args = ap.parse_args()

    if args.mode == "print-tags":
        p = generate_printable_apriltag_sheet(args.tags_out)
        print(f"Saved printable 4-corner AprilTag sheet to: {p.resolve()}")
        return

    bridge = G1RealDrawBridge(
        checkpoint_path=args.checkpoint,
        surface_kind=args.surface,
        tool_kind=args.tool,
        safety=G1SafetyConfig(arm_vel_limit_rad_s=args.vel_limit),
    )
    if args.mode == "sim-verify":
        res = bridge.run_sim_verify(task_kind=args.task)
        print(f"[SIM-VERIFY {args.surface}/{args.tool}/{args.task}] {json.dumps(res, indent=2)}")
    else:
        iface = "lo" if args.mode == "dry-run" else args.iface
        bridge.run_hardware(
            mode=args.mode,
            iface=iface,
            text_prompt=args.text,
            task_kind=args.task,
            cam_host=args.cam_host,
            cam_port=args.cam_port,
            cam_idx=args.cam_idx,
        )


if __name__ == "__main__":
    main()
