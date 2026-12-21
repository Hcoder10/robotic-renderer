"""Precision residual RL environment for Unitree G1 EDU U8 + BrainCo Revo 2 drawing."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple
import numpy as np

from ..control.ik_controller import G1WholeBodyIK
from ..control.tactile_admittance import TactileAdmittance
from ..corpus.ui_widgets import DrawingTask, TimedWaypoint, plan_drawing_waypoints, sample_corpus_task
from ..sim.configs import (
    SurfaceConfig,
    SurfaceKind,
    ToolConfig,
    TOOLS,
    make_surface_preset,
    sample_randomized_surface_and_tool,
)
from ..sim.env_core import G1DrawSim, RIGHT_ARM_JOINTS, WAIST_JOINTS
from ..sim.ink_canvas import InkMetrics


@dataclass
class RLConfig:
    """Configuration for the sim2real-ready Hybrid IK + Precision Residual RL drawing environment."""

    control_dt: float = 0.02  # 50 Hz RL policy rate (10 physics substeps of 2ms)
    lookahead_k: int = 6
    max_episode_steps: int = 220  # diverse multi-stroke training window
    domain_randomize: bool = True
    allowed_surfaces: Tuple[SurfaceKind, ...] = ("flat_whiteboard", "whiteboard", "easel", "paper_desk")
    categories: Optional[Tuple[str, ...]] = None  # None = all fonts, OpenUI widgets, SVGs, geometry
    calib_pos_noise_m: float = 0.0060  # ±6.0 mm D435i stereo / touch-off residual plane error
    calib_tilt_noise_rad: float = 0.042  # ±2.4 deg unknown board pitch/roll tilt error
    sway_amp_max_m: float = 0.0055  # gantry / standing torso sway amplitude
    # Heavy Sim2Real hardware randomization (matches real G1 EDU U8 gantry-lowcmd & arm-sdk + Revo 2!)
    sim2real_pd_noise: float = 0.22  # ±22% global motor PD stiffness mismatch
    sim2real_per_joint_pd_jitter: float = 0.14  # ±14% independent per-joint stiffness mismatch
    sim2real_damping_noise: float = 0.35  # ±35% gearbox damping / friction mismatch
    sim2real_gravity_comp_noise: float = 0.14  # ±14% unmodeled wrist/hand gravity feedforward mismatch
    sim2real_action_delay_max: int = 3  # 0-3 steps (0-60ms) DDS control latency
    sim2real_sensor_noise: float = 1.0  # encoder/tactile/torque sensor noise scale
    force_bias_range_n: float = 0.40  # ±0.40 N static FOC tau_est gravity residual
    force_noise_n: float = 0.25  # 0.25 N FOC tau_est noise
    tip_calib_noise_m: float = 0.0028  # ±2.8 mm startup hand-placement / touch-off tip residual
    lock_waist_prob: float = 0.65  # 65% 7-DOF arm-only waist-locked (exact match to real G1 gantry-lowcmd!)
    vis_servo_prob: float = 0.15  # 85% ZERO visual-servo oracle -> pure real-G1 proprioception + torque + tactile!
    vel_limit_range: Tuple[float, float] = (0.80, 3.0)  # covers real G1 0.85 rad/s up to fast 3.0 rad/s!
    # Explicit deterministic overrides for harsh sim2real stress evaluations (None = use DR / default)
    force_lock_waist: Optional[bool] = None
    force_vis_servo: Optional[bool] = None
    force_vel_limit: Optional[float] = None
    enable_left_paper_pinning: bool = True  # bi-manual left Revo 2 holds loose paper in place!
    use_tactile_admittance_base: bool = True
    # Action residual bounds (surgical sub-mm precision residual around hybrid IK — safe for real G1 arm_sdk!)
    max_duv_m: float = 0.0040  # ±4.0 mm fine corner/compliance residual
    max_dz_m: float = 0.0040   # ±4.0 mm normal force/depth trim
    max_dpitch_rad: float = 0.08
    canvas_res: Tuple[int, int] = (384, 288)
    fix_pelvis_base: bool = True


class G1PrecisionDrawEnv:
    """Gymnasium-compatible RL environment optimizing physical ink precision on arbitrary surfaces.

    Zero action (np.zeros(5)) executes the clean analytical baseline (Whole-Body DLS IK +
    Tactile Admittance); RL learns corner-sharpness lead/lag, contact compliance under unknown
    surface calibration & tool friction, optimal pen/pencil tilt, and adaptive stroke pacing.
    """

    ACT_DIM = 7  # [du, dv, dz_n, dpitch, advance_pace, thumb_grip_trim, finger_wrap_trim]

    def __init__(
        self,
        cfg: Optional[RLConfig] = None,
        fixed_surface: Optional[SurfaceConfig] = None,
        fixed_tool: Optional[ToolConfig] = None,
        fixed_task: Optional[DrawingTask] = None,
        seed: int = 42,
    ) -> None:
        self.cfg = cfg if cfg is not None else RLConfig()
        self.fixed_surface = fixed_surface
        self.fixed_tool = fixed_tool
        self.fixed_task = fixed_task
        self.rng = np.random.default_rng(seed)

        self.sim: Optional[G1DrawSim] = None
        self.ik: Optional[G1WholeBodyIK] = None
        self.admittance: Optional[TactileAdmittance] = None
        self.task: Optional[DrawingTask] = None
        self.waypoints: List[TimedWaypoint] = []

        self._wp_cursor: float = 0.0
        self._step_count: int = 0
        self._prev_action = np.zeros(self.ACT_DIM, dtype=np.float64)
        self._prev_tip_uvz = np.zeros(3, dtype=np.float64)
        self._prev_f_est = 0.0
        self._prev_slip_m = 0.0
        self._prev_err_uv = np.zeros(2, dtype=np.float64)
        self._ep_return = 0.0
        self._act_queue: Deque[np.ndarray] = deque()
        self._action_delay: int = 0
        self._gate_wait: int = 0
        self._prev_pen_down: bool = False
        self._stroke_contact_locked: bool = False
        self._left_pin_uv = np.zeros(2, dtype=np.float64)
        self._vis_uv_bias = np.zeros(2, dtype=np.float64)  # 10Hz head RGB camera visual-servo offset (disabled in blind sim2real eps!)
        self._use_waist_ep: bool = True
        self._use_vis_servo_ep: bool = True

        obs0, _ = self.reset(seed=seed)
        self.obs_dim = int(obs0.shape[0])
        self.act_dim = self.ACT_DIM

    def reset(
        self,
        seed: Optional[int] = None,
        surface: Optional[SurfaceConfig] = None,
        tool: Optional[ToolConfig] = None,
        task: Optional[DrawingTask] = None,
        full_task: bool = False,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        if self.sim is not None:
            self.sim.close()

        # 1) Select or domain-randomize surface + writing tool
        if surface is not None and tool is not None:
            surf, tl = surface, tool
        elif self.fixed_surface is not None and self.fixed_tool is not None:
            surf, tl = self.fixed_surface, self.fixed_tool
        elif self.cfg.domain_randomize:
            surf, tl = sample_randomized_surface_and_tool(self.rng, self.cfg.allowed_surfaces)
        else:
            surf, tl = make_surface_preset("whiteboard"), TOOLS["dry_erase"]

        # 2) Sample simulated D435i plane calibration error + heavy real-G1 hardware randomization
        ep_noise_seed = int(self.rng.integers(1, 2**31 - 1))
        if self.cfg.domain_randomize and surface is None:
            calib_off = tuple(self.rng.uniform(-self.cfg.calib_pos_noise_m, self.cfg.calib_pos_noise_m, size=3))
            calib_tilt = tuple(self.rng.uniform(-self.cfg.calib_tilt_noise_rad, self.cfg.calib_tilt_noise_rad, size=2))
            sway_amp = float(self.rng.uniform(0.0, self.cfg.sway_amp_max_m))
            sway_freq = float(self.rng.uniform(0.25, 0.95))
            pd_scale = float(self.rng.uniform(1.0 - self.cfg.sim2real_pd_noise, 1.0 + self.cfg.sim2real_pd_noise))
            per_joint_pd = float(self.cfg.sim2real_per_joint_pd_jitter)
            arm_damp = float(self.rng.uniform(1.0 - self.cfg.sim2real_damping_noise, 1.0 + self.cfg.sim2real_damping_noise))
            gcomp_scale = float(
                self.rng.uniform(1.0 - self.cfg.sim2real_gravity_comp_noise, 1.0 + self.cfg.sim2real_gravity_comp_noise)
            )
            noise_scale = float(self.cfg.sim2real_sensor_noise)
            f_bias_rng = float(self.cfg.force_bias_range_n)
            f_noise = float(self.cfg.force_noise_n)
            self._action_delay = int(self.rng.integers(0, self.cfg.sim2real_action_delay_max + 1))
            # Match real G1 gantry-lowcmd / arm-sdk: 65% waist-locked 7-DOF arm-only!
            lock_waist = bool(self.rng.random() < self.cfg.lock_waist_prob)
            use_vis_servo = bool(self.rng.random() < self.cfg.vis_servo_prob)
            # Sample velocity limit: 50% in real-G1 safe band [0.80, 1.45] rad/s, 50% up to 3.0 rad/s!
            v_lo, v_hi = self.cfg.vel_limit_range
            if self.rng.random() < 0.55:
                vel_lim = float(self.rng.uniform(v_lo, min(1.45, v_hi)))
            else:
                vel_lim = float(self.rng.uniform(min(1.45, v_hi), v_hi))
        else:
            calib_off = (0.0, 0.0, 0.0)
            calib_tilt = (0.0, 0.0)
            sway_amp = 0.0
            sway_freq = 0.6
            pd_scale = 1.0
            per_joint_pd = 0.0
            arm_damp = 1.0
            gcomp_scale = 1.0
            noise_scale = 0.0
            f_bias_rng = 0.18
            f_noise = 0.16
            self._action_delay = 0
            lock_waist = False
            use_vis_servo = True
            vel_lim = 3.5

        if self.cfg.force_lock_waist is not None:
            lock_waist = bool(self.cfg.force_lock_waist)
        if self.cfg.force_vis_servo is not None:
            use_vis_servo = bool(self.cfg.force_vis_servo)
        if self.cfg.force_vel_limit is not None:
            vel_lim = float(self.cfg.force_vel_limit)

        self._use_waist_ep = not lock_waist
        self._use_vis_servo_ep = use_vis_servo

        self.sim = G1DrawSim(
            surface=surf,
            tool=tl,
            canvas_res=self.cfg.canvas_res,
            fix_pelvis_base=self.cfg.fix_pelvis_base,
            calibration_offset_m=calib_off,
            calibration_tilt_err_rad=calib_tilt,
            pd_gain_scale=pd_scale,
            sensor_noise_scale=noise_scale,
            per_joint_pd_jitter=per_joint_pd,
            arm_damping_scale=arm_damp,
            gravity_comp_scale=gcomp_scale,
            force_bias_range_n=f_bias_rng,
            force_noise_n=f_noise,
            gantry_locked_waist=lock_waist,
            noise_seed=ep_noise_seed,
        )
        self.sim.sway_amp_m = sway_amp
        self.sim.sway_freq_hz = sway_freq
        self.ik = G1WholeBodyIK(self.sim, max_joint_vel=vel_lim)
        self.admittance = TactileAdmittance(tl)

        # 3) Sample or assign drawing task from multi-font / OpenUI / SVG / geometric corpus
        if task is not None:
            self.task = task
        elif self.fixed_task is not None:
            self.task = self.fixed_task
        else:
            self.task = sample_corpus_task(surf.width, surf.height, self.rng, categories=self.cfg.categories)

        all_wps = plan_drawing_waypoints(
            self.task.strokes_uv_m,
            step_m=0.0016,
            pen_up_z_m=0.028,
            touch_down_steps=5,
            lift_off_steps=5,
            travel_step_m=0.011,
        )
        if not full_task and len(all_wps) > self.cfg.max_episode_steps:
            # Slice a contiguous multi-stroke window for rapid diverse RL training
            max_start = max(1, len(all_wps) - self.cfg.max_episode_steps)
            start_i = int(self.rng.integers(0, max_start))
            self.waypoints = all_wps[start_i : start_i + self.cfg.max_episode_steps]
        else:
            self.waypoints = all_wps

        # Render the exact target strokes covered by this episode onto target_mask for scoring
        ep_strokes = self._extract_active_strokes(self.waypoints)
        self.sim.canvas.render_target_strokes(ep_strokes, ink_width_mm=tl.ink_width_mm)

        # Move pen cleanly to initial approach point above first waypoint (and plant left hand on loose paper!)
        self._wp_cursor = 0.0
        self._step_count = 0
        self._prev_action[:] = 0.0
        self._ep_return = 0.0
        self._gate_wait = 0
        self._prev_pen_down = False
        self._stroke_contact_locked = False
        self._act_queue.clear()
        for _ in range(self._action_delay):
            self._act_queue.append(np.zeros(self.ACT_DIM, dtype=np.float64))
        self._left_pin_uv = np.array([-0.42 * surf.width, -0.32 * surf.height], dtype=np.float64)
        self._vis_uv_bias[:] = 0.0
        self._move_to_start_waypoint()

        # Re-anchor settled in-hand tool reference AFTER lifting to start waypoint so step 0 starts at 0.0mm slip!
        g_pos = self.sim.data.site_xpos[self.sim.right_grasp_site]
        g_rot = self.sim.data.site_xmat[self.sim.right_grasp_site].reshape(3, 3)
        self.sim._settled_tool_local = g_rot.T @ (self.sim.data.site_xpos[self.sim.tool_grip_site] - g_pos)

        tip_fk, _ = self.sim.get_fk_pen_tip_world()
        c_est, u_est, v_est, n_est = self.sim.get_estimated_canvas_frame()
        d_fk = tip_fk - c_est
        self._prev_tip_uvz = np.array(
            [float(np.dot(d_fk, u_est)), float(np.dot(d_fk, v_est)), float(np.dot(d_fk, n_est))], dtype=np.float64
        )
        self._prev_f_est = 0.0
        self._prev_slip_m = 0.0
        self._prev_err_uv[:] = 0.0
        self._err_uv_int = np.zeros(2, dtype=np.float64)
        self._corner_wait = 0
        self._unload_ticks = 0
        self._contact_recover_wait = 0

        info = {
            "surface": surf.kind,
            "canvas_wh": (surf.width, surf.height),
            "tool": tl.kind,
            "task": self.task.name,
            "category": self.task.category,
            "n_waypoints": len(self.waypoints),
        }
        return self._get_obs(), info

    @staticmethod
    def _extract_active_strokes(wps: Sequence[TimedWaypoint]) -> List[np.ndarray]:
        strokes: List[np.ndarray] = []
        cur: List[Tuple[float, float]] = []
        for wp in wps:
            if wp.pen_down:
                cur.append((wp.u_m, wp.v_m))
            elif cur:
                strokes.append(np.asarray(cur, dtype=np.float64))
                cur = []
        if cur:
            strokes.append(np.asarray(cur, dtype=np.float64))
        return strokes

    def _step_left_paper_pinning(self, pen_u: float, pen_v: float, z_press: Optional[float] = None) -> None:
        """Bi-manual left Revo 2 loose-paper hold: plants firmly at left corner margin without lifting or bouncing!"""
        assert self.sim is not None and self.ik is not None
        if self.sim.surface.reset_mode != "replace_sheet" or not self.cfg.enable_left_paper_pinning:
            return
        w, h = self.sim.surface.width, self.sim.surface.height
        # Hold rock-solid well inside bottom-left paper corner margin (never slips off edge even on angled sheets!)
        self._left_pin_uv = np.array([-0.36 * w, -0.35 * h], dtype=np.float64)

        # Smooth overdamped left-hand paper pinning admittance (steady ~10 N compliant silicone hold across 68-86 cm tables!)
        if z_press is None:
            f_left_raw = self.sim.get_left_contact_force()
            if not hasattr(self, "_left_pin_f_filt"):
                self._left_pin_f_filt = f_left_raw
            self._left_pin_f_filt = 0.25 * f_left_raw + 0.75 * self._left_pin_f_filt
            if not hasattr(self, "_left_pin_z"):
                self._left_pin_z = -0.0065
            f_err = 14.0 - self._left_pin_f_filt
            self._left_pin_z = float(np.clip(self._left_pin_z - 0.00032 * f_err, -0.020, 0.004))
            z_use = self._left_pin_z
        else:
            z_use = float(z_press)
            self._left_pin_z = z_use
            self._left_pin_f_filt = self.sim.get_left_contact_force()

        self.sim.set_revo2_normalized("left", (0.15, 0.15, 0.20, 0.20, 0.35, 0.42))
        c_est, u_est, v_est, n_est = self.sim.get_estimated_canvas_frame()
        p_pin = c_est + self._left_pin_uv[0] * u_est + self._left_pin_uv[1] * v_est + z_use * n_est
        des_l_axis = self.ik.desired_tool_axis(n_est, v_est, tilt_rad=0.16, u_axis=u_est, right_hand_slant_rad=0.0)
        jn_l, qc_l, _ = self.ik.solve_step(
            p_pin, des_l_axis, arm="left", dt=self.cfg.control_dt, n_iters=6, use_waist=False, ori_weight=0.02
        )
        self.sim.set_joint_targets(jn_l, qc_l)

    def _move_to_start_waypoint(self) -> None:
        assert self.sim is not None and self.ik is not None
        if not self.waypoints:
            return
        wp0 = self.waypoints[0]
        c_est, u_est, v_est, n_est = self.sim.get_estimated_canvas_frame()
        des_axis = self.ik.desired_tool_axis(n_est, v_est, self.sim.tool.preferred_tilt_rad, u_axis=u_est)
        p_init = c_est + wp0.u_m * u_est + wp0.v_m * v_est + 0.036 * n_est
        # Position left hand cleanly FROM ABOVE onto loose paper margin FIRST with solid 10N preload before step 0!
        saved_vlim = self.ik.max_joint_vel
        self.ik.max_joint_vel = max(saved_vlim, 3.0)
        ori_w0 = 0.08 if (not self._use_waist_ep) else 0.14
        roll_w0 = 0.045 if (not self._use_waist_ep) else 0.075
        for k in range(95):
            if self.sim.surface.reset_mode == "replace_sheet" and self.cfg.enable_left_paper_pinning:
                z_pin = 0.045 * max(0.0, 1.0 - k / 28.0) - 0.0065 * min(1.0, k / 28.0)
                self._step_left_paper_pinning(wp0.u_m, wp0.v_m, z_press=z_pin)
            jnames, q_cmd, err = self.ik.solve_step(
                p_init, des_axis, arm="right", dt=self.cfg.control_dt, n_iters=6,
                use_waist=self._use_waist_ep, ori_weight=ori_w0, roll_weight=roll_w0,
            )
            self.sim.set_joint_targets(jnames, q_cmd)
            self.sim.step_physics(n_substeps=10, intended_pen_down=False)
            if k >= 38 and err < 0.004:
                break
        self.ik.max_joint_vel = saved_vlim
        # Update startup touch-off calibrated tip offset after initial lift (matches real-G1 touch-off before writing!)
        _, tip_loc1, ax_loc1 = self.sim.get_tool_in_hand_state()
        noise_m = (
            self.rng.normal(0.0, self.cfg.tip_calib_noise_m * self.sim.sensor_noise_scale, size=3)
            if self.sim.sensor_noise_scale > 0.0
            else np.zeros(3)
        )
        self.sim._cal_tip_local = tip_loc1.copy() + noise_m
        self.sim._cal_axis_local = ax_loc1 / max(np.linalg.norm(ax_loc1), 1e-8)
        # Zero active loose paper drift from startup settling + tare real-sensor air baseline
        if self.sim.paper_joints and self.sim.active_sheet_idx < len(self.sim.paper_joints):
            qu, qv, qy, _, _ = self.sim.paper_joints[self.sim.active_sheet_idx]
            self.sim.data.qpos[qu] = 0.0
            self.sim.data.qpos[qv] = 0.0
            self.sim.data.qpos[qy] = 0.0
            self.sim._paper_vel_uvy[:] = 0.0
        for _ in range(4):
            self.sim.estimate_contact_from_real_sensors(n_est, u_est, v_est, pen_down=False)
        self.sim.canvas.clear()

    def _cur_wp(self, offset: int = 0) -> TimedWaypoint:
        idx = int(np.clip(int(round(self._wp_cursor)) + offset, 0, max(len(self.waypoints) - 1, 0)))
        return self.waypoints[idx]

    def _get_obs(self) -> np.ndarray:
        """100% real-robot-observable state vector (FK encoders + arm torque force est + Revo 2 tactile + IMU)."""
        assert self.sim is not None
        wp = self._cur_wp(0)
        c_est, u_est, v_est, n_est = self.sim.get_estimated_canvas_frame()
        # Real-robot FK tip pose (zero MuJoCo freejoint oracle!)
        tip_fk, rot_fk = self.sim.get_fk_pen_tip_world()
        d_est = tip_fk - c_est
        tip_u = float(np.dot(d_est, u_est))
        tip_v = float(np.dot(d_est, v_est))
        tip_z = float(np.dot(d_est, n_est))
        cur_uvz = np.array([tip_u, tip_v, tip_z], dtype=np.float64)
        vel_uvz = (cur_uvz - self._prev_tip_uvz) / max(self.cfg.control_dt, 1e-4)

        # Real-robot-observable contact force & Revo 2 tactile delta (zero pen-tip oracle sensor!)
        f_n_est, f_tang_est, t_delta = self.sim.estimate_contact_from_real_sensors(
            n_est, u_est, v_est, pen_down=wp.pen_down
        )
        tilt_fk = float(np.arccos(np.clip(np.dot(rot_fk[:, 0], -n_est), -1.0, 1.0)))
        f_tgt = max(self.sim.tool.f_target, 0.5)
        f_dot = (f_n_est - self._prev_f_est) / max(self.cfg.control_dt, 1e-4)

        err_u = wp.u_m - tip_u
        err_v = wp.v_m - tip_v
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

        # Lookahead stroke horizon (allows anticipating corners & pen lifts!)
        look_feats = []
        for k in range(1, self.cfg.lookahead_k + 1):
            wk = self._cur_wp(k)
            look_feats.extend(
                [
                    np.clip((wk.u_m - wp.u_m) * 20.0, -3.0, 3.0),
                    np.clip((wk.v_m - wp.v_m) * 20.0, -3.0, 3.0),
                    np.clip((wk.z_n - wp.z_n) * 25.0, -3.0, 3.0),
                    1.0 if wk.pen_down else 0.0,
                ]
            )
        look_arr = np.asarray(look_feats, dtype=np.float32)

        # Real BrainCo Revo 2 5-fingertip tactile feedback (rt/brainco/right/state)
        revo_touch = self.sim.get_revo2_tactile("right")
        if self.sim.sensor_noise_scale > 0.0:
            revo_touch = np.maximum(0.0, revo_touch + self.rng.normal(0.0, 0.35 * self.sim.sensor_noise_scale, size=5))
        revo_touch_n = np.clip(revo_touch / 15.0, 0.0, 3.0).astype(np.float32)

        # Real-sensor contact + tactile shift features (100% sim2real transferrable!)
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

        # Known runtime context: continuous surface tilt (sin, cos) + loose-paper flag + tool kind (3) + canvas WH (2)
        tilt_s = float(self.sim.surface.tilt_from_vertical_rad)
        tk = self.sim.tool.kind
        ctx_vec = np.array(
            [
                float(np.sin(tilt_s)),
                float(np.cos(tilt_s)),
                1.0 if self.sim.surface.reset_mode == "replace_sheet" else 0.0,
                1.0 if tk == "dry_erase" else 0.0,
                1.0 if tk == "pen" else 0.0,
                1.0 if tk == "pencil" else 0.0,
                self.sim.surface.width,
                self.sim.surface.height,
            ],
            dtype=np.float32,
        )

        # Real G1 proprioception (rt/lowstate: waist + right arm + pelvis IMU gyro)
        q_upper = self.sim.get_joint_positions(WAIST_JOINTS + RIGHT_ARM_JOINTS)
        dq_arm = self.sim.get_joint_velocities(RIGHT_ARM_JOINTS) * 0.35
        _, _, pelv_gyro = self.sim.get_pelvis_state()
        if self.sim.sensor_noise_scale > 0.0:
            q_upper = q_upper + self.rng.normal(0.0, 0.003 * self.sim.sensor_noise_scale, size=q_upper.shape)
            dq_arm = dq_arm + self.rng.normal(0.0, 0.015 * self.sim.sensor_noise_scale, size=dq_arm.shape)
            pelv_gyro = pelv_gyro + self.rng.normal(0.0, 0.015 * self.sim.sensor_noise_scale, size=3)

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
                np.clip(pelv_gyro, -3.0, 3.0).astype(np.float32),
            ]
        )
        return obs

    def step(
        self,
        action: np.ndarray,
        on_frame: Optional[Callable[[G1DrawSim], None]] = None,
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        assert self.sim is not None and self.ik is not None and self.admittance is not None
        raw_act = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        # Apply randomized sim2real DDS control latency (0-2 steps = 0-40ms)
        if self._action_delay > 0:
            self._act_queue.append(raw_act)
            act = self._act_queue.popleft()
        else:
            act = raw_act

        wp = self._cur_wp(0)
        du = act[0] * self.cfg.max_duv_m
        dv = act[1] * self.cfg.max_duv_m
        dz_rl = act[2] * self.cfg.max_dz_m
        dpitch = act[3] * self.cfg.max_dpitch_rad
        # Adaptive pacing: slow slightly on sharp corners, speed up on straights (a=0 -> 1.0)
        advance = float(np.clip(1.0 + 0.40 * act[4], 0.50, 1.40))

        # Modulate official BrainCo Revo 2 human tripod pinch symmetrically around balanced 3-finger force closure
        base_grip = np.array(self.sim.tool.revo2_grasp_q, dtype=np.float64)
        thumb_trim = 0.04 * float(act[5])
        finger_trim = 0.03 * float(act[6])
        grip_cmd = base_grip.copy()
        grip_cmd[0] = float(np.clip(base_grip[0] + thumb_trim, 0.35, 0.92))
        grip_cmd[1] = float(np.clip(base_grip[1] + 0.5 * thumb_trim, 0.55, 0.96))
        grip_cmd[2] = float(np.clip(base_grip[2] + finger_trim, 0.30, 0.85))
        grip_cmd[3] = float(np.clip(base_grip[3] + finger_trim, 0.30, 0.88))
        self.sim.set_revo2_normalized("right", grip_cmd)

        # Keep loose paper firmly pinned with closed-loop left BrainCo Revo 2 hand during entire drawing!
        self._step_left_paper_pinning(wp.u_m, wp.v_m, z_press=None)

        # 100% real-robot-observable FK tip state + hysteresis-free 10Hz head RGB visual-servo static offset!
        c_est, u_est, v_est, n_est = self.sim.get_estimated_canvas_frame()
        tip_fk, _ = self.sim.get_fk_pen_tip_world()
        d_fk = tip_fk - c_est
        tip_u_fk = float(np.dot(d_fk, u_est)) + float(self._vis_uv_bias[0])
        tip_v_fk = float(np.dot(d_fk, v_est)) + float(self._vis_uv_bias[1])
        tip_z_fk = float(np.dot(d_fk, n_est))
        err_u_fk = wp.u_m - tip_u_fk
        err_v_fk = wp.v_m - tip_v_fk
        err_uv_fk = float(np.hypot(err_u_fk, err_v_fk))

        f_est_prev, _, _ = self.sim.estimate_contact_from_real_sensors(n_est, u_est, v_est, pen_down=wp.pen_down)

        # Reset stroke contact lock whenever transitioning from pen_up -> pen_down
        if wp.pen_down and not self._prev_pen_down:
            self._stroke_contact_locked = False
            self._gate_wait = 0
            self._contact_recover_wait = 0
        elif not wp.pen_down and self._prev_pen_down:
            self._gate_wait = 0
            self._contact_recover_wait = 0

        # Base tactile admittance along surface normal (using real-sensor estimated force!)
        z_adm = self.admittance.update(f_est_prev, wp.pen_down, dt=self.cfg.control_dt) if self.cfg.use_tactile_admittance_base else 0.0

        # Sub-Millimeter Fine-Detail 4-Gate Motion Control (crisp 12mm text & 7mm arrowheads!)
        wp_next = self._cur_wp(1)
        u_cmd = wp.u_m - float(self._vis_uv_bias[0]) + du
        v_cmd = wp.v_m - float(self._vis_uv_bias[1]) + dv

        if not wp.pen_down:
            self._err_uv_int *= 0.55
            self._corner_wait = 0
            self._unload_ticks = 0
            self._contact_recover_wait = 0
            if (tip_z_fk < 0.015 or f_est_prev > 0.15 or self._prev_pen_down) and (
                self._prev_pen_down or wp.z_n > 0.012
            ) and self._gate_wait < 32:
                # Gate 1 (Instant Crisp Vertical Lift-Off): freeze raw FK (u, v) and pull straight off board (even at 0.85 rad/s)!
                u_cmd = float(np.dot(d_fk, u_est))
                v_cmd = float(np.dot(d_fk, v_est))
                z_cmd = 0.044
                advance = 0.0
                self._gate_wait += 1
            elif wp.z_n < 0.024 and err_uv_fk > 0.00095 and self._gate_wait < 45:
                # Gate 2 (Sub-mm Air-Travel Arrival): align to <0.95mm directly above stroke start before descending!
                u_cmd = wp.u_m - float(self._vis_uv_bias[0]) + float(np.clip(0.68 * err_u_fk, -0.008, 0.008)) + du
                v_cmd = wp.v_m - float(self._vis_uv_bias[1]) + float(np.clip(0.68 * err_v_fk, -0.008, 0.008)) + dv
                z_cmd = 0.024
                advance = 0.0
                self._gate_wait += 1
            else:
                # Soft controlled descent: glide gently down to +2.5mm above estimated contact height (ZERO slams!)
                z_surf_est = self.admittance._nominal_comp() + self.admittance.z_plane_bias
                if wp.z_n < 0.016:
                    z_cmd = max(z_surf_est + 0.0025, min(wp.z_n, tip_z_fk - 0.0028)) + 0.20 * dz_rl
                else:
                    z_cmd = wp.z_n + 0.30 * dz_rl
                self._gate_wait = 0
        else:
            near_vertex = (wp.curvature >= 14.0) or (wp_next.curvature >= 14.0) or (not wp_next.pen_down)
            # 1) Velocity feedforward ONLY on smooth segments (ZERO overshoot at sharp corners/arrowheads/endpoints!)
            if wp_next.pen_down and self._stroke_contact_locked and not near_vertex:
                vff_u = 0.92 * (wp_next.u_m - wp.u_m)
                vff_v = 0.92 * (wp_next.v_m - wp.v_m)
            else:
                vff_u, vff_v = 0.0, 0.0

            # 2) Directional fingertip-compliance lead (pre-compensates Revo 2 silicone bend along stroke tangent!)
            t_norm = float(np.hypot(wp.tangent_u, wp.tangent_v))
            if t_norm > 0.5 and self._stroke_contact_locked and wp_next.pen_down and not near_vertex:
                k_flex = 0.00062 * min(f_est_prev, 2.5)
                flex_u = k_flex * (wp.tangent_u / t_norm)
                flex_v = k_flex * (wp.tangent_v / t_norm)
            else:
                flex_u, flex_v = 0.0, 0.0

            # 3) Closed-loop FK + visual-servo critically damped PI contour tracking
            self._err_uv_int = np.clip(self._err_uv_int * 0.86 + np.array([err_u_fk, err_v_fk]) * 0.11, -0.0040, 0.0040)
            u_cmd = (
                wp.u_m
                - float(self._vis_uv_bias[0])
                + vff_u
                + flex_u
                + float(np.clip(0.64 * err_u_fk + self._err_uv_int[0], -0.009, 0.009))
                + du
            )
            v_cmd = (
                wp.v_m
                - float(self._vis_uv_bias[1])
                + vff_v
                + flex_v
                + float(np.clip(0.64 * err_v_fk + self._err_uv_int[1], -0.009, 0.009))
                + dv
            )
            z_cmd = z_adm + dz_rl

            # Curvature-adaptive pacing: glide crisply on straights, slow smoothly around tight curves & small letters!
            if wp.curvature > 10.0:
                advance *= float(np.clip(1.0 - 0.015 * (wp.curvature - 10.0), 0.45, 1.0))

            if not self._stroke_contact_locked:
                # Gate 3 (Feather-Soft Touchdown Lock): briskly close air gap, then feather-land last 5mm (ZERO 10N slam!)
                u_cmd = wp.u_m - float(self._vis_uv_bias[0]) + float(np.clip(0.65 * err_u_fk, -0.006, 0.006))
                v_cmd = wp.v_m - float(self._vis_uv_bias[1]) + float(np.clip(0.65 * err_v_fk, -0.006, 0.006))
                z_surf_est = self.admittance._nominal_comp() + self.admittance.z_plane_bias
                if f_est_prev >= 0.85 * self.sim.tool.f_min:
                    self._stroke_contact_locked = True
                    z_anchor = tip_z_fk + (0.0008 if f_est_prev > 1.5 * self.sim.tool.f_target else -0.0005)
                    self.admittance.anchor_at_contact(z_anchor)
                    z_cmd = z_anchor + dz_rl
                    self._gate_wait = 0
                elif self._gate_wait >= 32:
                    # Timeout without contact: proceed with admittance WITHOUT corrupting plane_bias with mid-air z!
                    self._stroke_contact_locked = True
                    z_cmd = max(-0.0185, min(z_adm, z_surf_est - 0.0020)) + dz_rl
                    self._gate_wait = 0
                else:
                    # Close air gap briskly (3.8 mm/tick) down to +5mm above board, then feather-touch at 1.2 mm/tick!
                    z_floor = max(-0.0185, z_surf_est - 0.0085)
                    step_dn = 0.0038 if tip_z_fk > z_surf_est + 0.005 else 0.0012
                    z_glide = tip_z_fk - step_dn
                    z_cmd = max(z_floor, min(z_glide, z_surf_est + 0.0040 - 0.0009 * self._gate_wait))
                    advance = 0.0
                    self._gate_wait += 1
            elif (not wp_next.pen_down) and self._unload_ticks < 3:
                # Gate 4 (Sub-mm Stroke-End Arrival + Stationary Vertical Unload -> ZERO hooks/smudges!):
                if err_uv_fk > 0.0009 and self._corner_wait < 4 and self._unload_ticks == 0:
                    u_cmd = wp.u_m - float(self._vis_uv_bias[0]) + float(np.clip(0.66 * err_u_fk + self._err_uv_int[0], -0.008, 0.008)) + du
                    v_cmd = wp.v_m - float(self._vis_uv_bias[1]) + float(np.clip(0.66 * err_v_fk + self._err_uv_int[1], -0.008, 0.008)) + dv
                    advance = 0.0
                    self._corner_wait += 1
                else:
                    u_cmd = wp.u_m - float(self._vis_uv_bias[0])
                    v_cmd = wp.v_m - float(self._vis_uv_bias[1])
                    z_cmd = 0.022 + 0.010 * self._unload_ticks
                    self._unload_ticks += 1
                    if f_est_prev >= 0.35 * self.sim.tool.f_min and self._unload_ticks < 3:
                        advance = 0.0
            elif f_est_prev < 0.72 * self.sim.tool.f_min and self._contact_recover_wait < 2:
                # Gentle 2-tick contact-recovery pause (never jams tool!)
                advance = 0.0
                z_cmd = max(-0.0185, z_cmd - 0.0008)
                self._contact_recover_wait += 1
            elif wp.curvature >= 18.0 and err_uv_fk > 0.0009 and self._corner_wait < 3:
                # Razor-sharp vertex arrival dwell (makes 7mm arrowheads & 12mm letters crisp!)
                advance = 0.0
                self._corner_wait += 1
            else:
                self._corner_wait = 0
                self._contact_recover_wait = 0

        p_target = c_est + u_cmd * u_est + v_cmd * v_est + z_cmd * n_est
        des_axis = self.ik.desired_tool_axis(
            n_est,
            v_est,
            tilt_rad=self.sim.tool.preferred_tilt_rad,
            pitch_trim_rad=dpitch,
            u_axis=u_est,
        )

        # Solve hybrid IK using real-robot FK (65% waist-locked 7-DOF gantry mode matching real Pinocchio runner!)
        ori_w = 0.08 if (not self._use_waist_ep) else (0.12 if self.sim.surface.is_horizontal else 0.16)
        roll_w = 0.045 if (not self._use_waist_ep) else 0.075
        jnames, q_cmd, _ = self.ik.solve_step(
            p_target,
            des_axis,
            arm="right",
            dt=self.cfg.control_dt,
            n_iters=6,
            use_waist=self._use_waist_ep,
            ori_weight=ori_w,
            roll_weight=roll_w,
            use_real_fk=True,
        )
        self.sim.set_joint_targets(jnames, q_cmd)

        # Step physics & update live physical ink canvas (and loose paper dynamics!)
        n_sub = max(1, int(round(self.cfg.control_dt / self.sim.model.opt.timestep)))
        self._prev_tip_uvz = np.array([tip_u_fk, tip_v_fk, tip_z_fk], dtype=np.float64)
        self._prev_f_est = f_est_prev
        self._prev_pen_down = wp.pen_down

        pinfo = self.sim.step_physics(n_substeps=n_sub, intended_pen_down=wp.pen_down)

        # Responsive 10Hz head RGB visual servo ONLY when enabled (disabled in 85% of DR episodes for true blind sim2real!)
        if self._use_vis_servo_ep and pinfo["deposited"] > 0.5 and (self._step_count % 5 == 0):
            tip_fk_now, _ = self.sim.get_fk_pen_tip_world()
            d_fk_now = tip_fk_now - c_est
            fk_u_now = float(np.dot(d_fk_now, u_est))
            fk_v_now = float(np.dot(d_fk_now, v_est))
            cam_noise = (
                self.rng.normal(0.0, 0.0004 * self.sim.sensor_noise_scale, size=2)
                if self.sim.sensor_noise_scale > 0.0
                else np.zeros(2)
            )
            obs_bias = np.array([pinfo["u_m"] - fk_u_now, pinfo["v_m"] - fk_v_now], dtype=np.float64) + cam_noise
            alpha_vis = 0.32 if wp.curvature < 16.0 else 0.12
            self._vis_uv_bias = np.clip((1.0 - alpha_vis) * self._vis_uv_bias + alpha_vis * obs_bias, -0.025, 0.025)
        if on_frame is not None:
            on_frame(self.sim)

        # Ultra-sharp sub-millimeter precision + stroke continuity + corner sharpness + anti-slip + paper-stability reward
        dist_uv_mm = float(np.hypot(pinfo["u_m"] - wp.u_m, pinfo["v_m"] - wp.v_m) * 1000.0)
        f_n = pinfo["f_normal"]
        slip_m = pinfo["tool_slip_m"]
        slip_mm = slip_m * 1000.0
        slip_vel_mm_s = max(0.0, (slip_m - self._prev_slip_m) / max(self.cfg.control_dt, 1e-4) * 1000.0)
        self._prev_slip_m = slip_m
        paper_drift_mm = float(pinfo.get("paper_drift_mm", 0.0))
        tl = self.sim.tool

        r_hold = 1.0 * float(np.exp(-((slip_mm / 12.0) ** 2))) + 0.5 * float(np.exp(-((slip_vel_mm_s / 28.0) ** 2)))
        r_paper = -0.10 * min(paper_drift_mm, 20.0) if self.sim.surface.reset_mode == "replace_sheet" else 0.0

        if wp.pen_down:
            # Extra 2.0x precision emphasis on sharp corners, arrowheads, and tight small-letter arcs!
            corner_boost = 2.0 if wp.curvature >= 12.0 else 1.0
            r_track = 5.8 * corner_boost * float(np.exp(-((dist_uv_mm / 0.65) ** 2)))
            if f_n >= tl.f_min:
                r_force = 2.8 * float(np.exp(-(((f_n - 1.15 * tl.f_target) / max(0.65 * tl.f_target, 0.55)) ** 2)))
            else:
                r_force = -2.6 if (self._stroke_contact_locked and self._unload_ticks == 0) else 0.0
            r_over = -0.30 * min(4.0, max(0.0, f_n - tl.f_max))
            r_prog = 0.54 * advance
            step_r = r_hold + r_track + r_force + r_over + r_prog + r_paper
        else:
            r_travel = 1.5 * float(np.exp(-((dist_uv_mm / 6.0) ** 2)))
            r_clear = 1.0 * float(np.exp(-(((pinfo["z_n"] - wp.z_n) / 0.014) ** 2)))
            r_smudge = -3.2 if f_n >= tl.f_min else 0.45
            step_r = r_hold + r_travel + r_clear + r_smudge + 0.35 * advance + r_paper

        dropped = self.sim.is_tool_dropped()
        r_drop = -50.0 if dropped else 0.0

        act_diff = raw_act - self._prev_action
        r_smooth = -0.055 * float(np.dot(act_diff, act_diff)) - 0.015 * float(np.dot(raw_act, raw_act))
        reward = step_r + r_drop + r_smooth

        self._prev_action = raw_act.copy()
        self._prev_err_uv = np.array([err_u_fk, err_v_fk], dtype=np.float64)
        self._wp_cursor += advance
        self._step_count += 1

        done_wps = self._wp_cursor >= max(len(self.waypoints) - 1, 1)
        truncated = self._step_count >= int(len(self.waypoints) * 3.8 + 150)
        terminated = bool(done_wps or dropped)

        info: Dict[str, Any] = {
            "dist_uv_mm": dist_uv_mm,
            "f_normal": f_n,
            "f_est": f_est_prev,
            "pen_down": wp.pen_down,
            "slip_mm": slip_mm,
            "paper_drift_mm": paper_drift_mm,
            "paper_yaw_deg": float(pinfo.get("paper_yaw_deg", 0.0)),
            "left_pin_force": float(pinfo.get("left_pin_force", 0.0)),
            "dropped": dropped,
            "progress": float(min(1.0, self._wp_cursor / max(len(self.waypoints) - 1, 1))),
        }

        if terminated or truncated:
            metrics: InkMetrics = self.sim.canvas.compute_metrics()
            if not dropped:
                terminal_bonus = (
                    32.0 * metrics.iou
                    + 30.0 * metrics.target_recall_1_5mm
                    + 24.0 * metrics.ink_precision_1_5mm
                    + 18.0 * metrics.target_recall_3mm
                    + 22.0 * float(np.exp(-((metrics.chamfer_mm / 1.8) ** 2)))
                    - 18.0 * metrics.smudge_ratio
                )
                reward += terminal_bonus
            info["metrics"] = metrics

        self._ep_return += reward
        info["ep_return"] = self._ep_return
        return self._get_obs(), float(reward), terminated, truncated, info

    def close(self) -> None:
        if self.sim is not None:
            self.sim.close()
            self.sim = None
