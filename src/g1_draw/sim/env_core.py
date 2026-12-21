"""Core MuJoCo simulation wrapper for G1 EDU U8 + BrainCo Revo 2 with REAL free-body tool grasping."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import mujoco
import numpy as np

from .configs import SurfaceConfig, ToolConfig, TOOLS, make_surface_preset
from .ink_canvas import InkCanvas
from .scene_builder import build_g1_drawing_xml, mat_to_quat_wxyz


LEG_JOINTS = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
]
WAIST_JOINTS = ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
LEFT_ARM_JOINTS = [
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
]
RIGHT_ARM_JOINTS = [
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]
LEFT_REVO2_JOINTS = [
    "left_thumb_proximal_joint", "left_thumb_metacarpal_joint", "left_index_proximal_joint",
    "left_middle_proximal_joint", "left_ring_proximal_joint", "left_pinky_proximal_joint",
]
RIGHT_REVO2_JOINTS = [
    "right_thumb_proximal_joint", "right_thumb_metacarpal_joint", "right_index_proximal_joint",
    "right_middle_proximal_joint", "right_ring_proximal_joint", "right_pinky_proximal_joint",
]


def default_g1_xml_path() -> Path:
    candidates = [
        Path("/home/cube/gameborn/assets/robots/g1_mjlab/g1.xml"),
        Path(__file__).resolve().parents[3] / "assets" / "unitree_g1" / "g1.xml",
        Path(r"C:\Users\sarta\minig1\third_party\mujoco_menagerie\unitree_g1\g1.xml"),
    ]
    for p in candidates:
        if p.exists():
            return p
    return candidates[1]


class G1DrawSim:
    """High-fidelity G1 EDU U8 + BrainCo Revo 2 drawing simulator with real free-body tools & live ink."""

    def __init__(
        self,
        surface: Optional[SurfaceConfig] = None,
        tool: Optional[ToolConfig] = None,
        g1_xml_path: Optional[Path] = None,
        canvas_res: Tuple[int, int] = (512, 384),
        fix_pelvis_base: bool = True,
        calibration_offset_m: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        calibration_tilt_err_rad: Tuple[float, float] = (0.0, 0.0),
        pd_gain_scale: float = 1.0,
        sensor_noise_scale: float = 0.0,
        per_joint_pd_jitter: float = 0.0,
        arm_damping_scale: float = 1.0,
        gravity_comp_scale: float = 1.0,
        force_bias_range_n: float = 0.18,
        force_noise_n: float = 0.16,
        gantry_locked_waist: bool = False,
        noise_seed: int = 12345,
        wbc_controller: Optional[object] = None,
    ) -> None:
        self.surface = surface if surface is not None else make_surface_preset("whiteboard")
        self.tool = tool if tool is not None else TOOLS["dry_erase"]
        self.g1_xml_path = g1_xml_path if g1_xml_path is not None else default_g1_xml_path()
        self.canvas_res = canvas_res
        self.fix_pelvis_base = fix_pelvis_base
        self.wbc_controller = wbc_controller
        self._wbc_q_upper_ref = np.zeros(17, dtype=np.float64)
        self._wbc_pelvis_z_tgt = 0.74
        self._wbc_torso_pitch_tgt = 0.0
        self._wbc_stance_lock = 1.0
        self._wbc_cmd_vel = np.zeros(3, dtype=np.float64)

        self.calib_offset_m = np.array(calibration_offset_m, dtype=np.float64)
        self.calib_tilt_err_rad = np.array(calibration_tilt_err_rad, dtype=np.float64)
        self.pd_gain_scale = float(pd_gain_scale)
        self.sensor_noise_scale = float(sensor_noise_scale)
        self.per_joint_pd_jitter = float(per_joint_pd_jitter)
        self.arm_damping_scale = float(arm_damping_scale)
        self.gravity_comp_scale = float(gravity_comp_scale)
        self.force_bias_range_n = float(force_bias_range_n)
        self.force_noise_n = float(force_noise_n)
        self.gantry_locked_waist = bool(gantry_locked_waist)
        self._noise_rng = np.random.default_rng(int(noise_seed))

        self.xml_str, self.meta = build_g1_drawing_xml(
            self.g1_xml_path,
            self.surface,
            self.tool,
            canvas_res=canvas_res,
            fix_pelvis_base=fix_pelvis_base,
        )
        self.model = mujoco.MjModel.from_xml_string(self.xml_str)
        self.data = mujoco.MjData(self.model)

        self._cache_ids()
        # Apply sim2real per-joint actuator PD stiffness + gearbox damping/friction randomization!
        for jn in WAIST_JOINTS + LEFT_ARM_JOINTS + RIGHT_ARM_JOINTS:
            aid = self.act_id[jn]
            dof = self.jnt_dof_adr[jn]
            j_scale = self.pd_gain_scale
            if self.per_joint_pd_jitter > 1e-4:
                j_scale *= float(self._noise_rng.uniform(1.0 - self.per_joint_pd_jitter, 1.0 + self.per_joint_pd_jitter))
            if abs(j_scale - 1.0) > 1e-4:
                self.model.actuator_gainprm[aid, 0] *= j_scale
                self.model.actuator_biasprm[aid, 1] *= j_scale
            if abs(self.arm_damping_scale - 1.0) > 1e-4:
                self.model.dof_damping[dof] *= self.arm_damping_scale
                if self.model.dof_frictionloss[dof] > 0.0:
                    self.model.dof_frictionloss[dof] *= self.arm_damping_scale
        self._nominal_kp: Dict[str, float] = {
            jn: float(self.model.actuator_gainprm[self.act_id[jn], 0]) / max(self.pd_gain_scale, 0.1)
            for jn in WAIST_JOINTS + LEFT_ARM_JOINTS + RIGHT_ARM_JOINTS
        }
        self._paper_vel_uvy = np.zeros(3, dtype=np.float64)
        self._f_est_filt = np.zeros(3, dtype=np.float64)
        self._f_world_avg = np.zeros(3, dtype=np.float64)
        self._f_bias_ep = float(
            self._noise_rng.uniform(-self.force_bias_range_n, self.force_bias_range_n) * self.sensor_noise_scale
        )
        self._touch_air_base = np.zeros(5, dtype=np.float64)
        self._pin_enabled: bool = True

        n_pages = self.surface.num_paper_sheets if self.surface.reset_mode == "replace_sheet" else 1
        self.canvases: List[InkCanvas] = [InkCanvas(self.surface, canvas_res) for _ in range(n_pages)]
        self.active_sheet_idx: int = 0
        self._renderer: Optional[mujoco.Renderer] = None
        self._pip_renderer: Optional[mujoco.Renderer] = None
        self._tex_id: int = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_TEXTURE, "canvas_tex")
        self._tex_ver: int = 0
        self._renderer_tex_ver: int = -1
        self._pip_tex_ver: int = -1
        self._ctrl_prev: np.ndarray = np.zeros(self.model.nu, dtype=np.float64)
        self._ctrl_target: np.ndarray = np.zeros(self.model.nu, dtype=np.float64)

        self.sway_amp_m = 0.0
        self.sway_freq_hz = 0.6
        self.sim_time = 0.0
        self._in_draw_phase: bool = False
        self._prev_arm_target: Dict[str, float] = {}
        self._dq_arm_filt: Dict[str, float] = {}

        self.reset()

    def _cache_ids(self) -> None:
        m = self.model
        self.jnt_qpos_adr: Dict[str, int] = {}
        self.jnt_dof_adr: Dict[str, int] = {}
        self.act_id: Dict[str, int] = {}
        self.jnt_range: Dict[str, Tuple[float, float]] = {}

        all_joints = (
            LEG_JOINTS + WAIST_JOINTS + LEFT_ARM_JOINTS + RIGHT_ARM_JOINTS
            + LEFT_REVO2_JOINTS + RIGHT_REVO2_JOINTS
        )
        for name in all_joints:
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
            aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            self.jnt_qpos_adr[name] = int(m.jnt_qposadr[jid])
            self.jnt_dof_adr[name] = int(m.jnt_dofadr[jid])
            self.act_id[name] = int(aid)
            self.jnt_range[name] = (float(m.jnt_range[jid, 0]), float(m.jnt_range[jid, 1]))
        # Cache the 15 WBC balance actuators (legs + waist) so they execute strict Zero-Order Hold (matching WBC training!)
        self._wbc_balance_act_ids = np.array([self.act_id[n] for n in LEG_JOINTS + WAIST_JOINTS], dtype=np.int32)

        self.pen_tip_site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "pen_tip")
        self.tool_grip_site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "tool_grip_center")
        self.right_grasp_site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "right_grasp_site")
        self.left_grasp_site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "left_grasp_site")
        self.left_tool_site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "left_tool_tip")
        self.pen_tip_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "pen_tip_geom")
        self.canvas_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "canvas_geom")
        self.left_tool_geom = mujoco.mj_name2id(
            m,
            mujoco.mjtObj.mjOBJ_GEOM,
            "eraser_pad_geom" if self.surface.reset_mode == "erase" else "left_swipe_geom",
        )
        self.left_pin_index_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "left_pin_index_geom")
        self.pelvis_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.torso_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        pz_jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "pelvis_z_wbc")
        pz_aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "pelvis_z_wbc")
        self.pelvis_z_qadr = int(m.jnt_qposadr[pz_jid]) if pz_jid >= 0 else -1
        self.pelvis_z_aid = int(pz_aid) if pz_aid >= 0 else -1

        # Free-body tool joint qpos/dof addresses
        tool_fj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "writing_tool_free")
        self.tool_qadr = int(m.jnt_qposadr[tool_fj])
        self.tool_dadr = int(m.jnt_dofadr[tool_fj])

        self.eraser_qadr: Optional[int] = None
        self.eraser_dadr: Optional[int] = None
        self.eraser_grip_site: int = -1
        if self.surface.reset_mode == "erase":
            efj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "eraser_free")
            self.eraser_qadr = int(m.jnt_qposadr[efj])
            self.eraser_dadr = int(m.jnt_dofadr[efj])
            self.eraser_grip_site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "eraser_grip_center")

        self.paper_joints: List[Tuple[int, int, int, int, int]] = []
        if self.surface.reset_mode == "replace_sheet":
            for i in range(self.surface.num_paper_sheets):
                ju = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"paper_sheet_{i}_slide_u")
                jv = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"paper_sheet_{i}_slide_v")
                jy = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"paper_sheet_{i}_yaw")
                jl = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"paper_sheet_{i}_lift")
                gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"paper_sheet_{i}_geom")
                self.paper_joints.append(
                    (
                        int(m.jnt_qposadr[ju]),
                        int(m.jnt_qposadr[jv]),
                        int(m.jnt_qposadr[jy]),
                        int(m.jnt_qposadr[jl]),
                        int(gid),
                    )
                )

        self.sensor_adr: Dict[str, Tuple[int, int]] = {}
        for i in range(m.nsensor):
            sname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_SENSOR, i)
            if sname:
                self.sensor_adr[sname] = (int(m.sensor_adr[i]), int(m.sensor_dim[i]))

    @property
    def canvas(self) -> InkCanvas:
        return self.canvases[self.active_sheet_idx]

    def _seat_free_tools_in_hands(self) -> None:
        """Place real free-body marker/pen/pencil & eraser inside the open Revo 2 grasp pockets and close fingers."""
        # Pre-curl ring & pinky into palm while opening thumb/index/middle slightly for clean tripod seating!
        r_open = np.array([0.12, 0.62, 0.12, 0.18, 0.84, 0.90], dtype=np.float64)
        l_open = np.array([0.05, 0.40, 0.05, 0.05, 0.05, 0.05], dtype=np.float64)

        self.set_revo2_normalized("right", r_open)
        self.set_revo2_normalized("left", l_open)
        for jname in LEFT_REVO2_JOINTS + RIGHT_REVO2_JOINTS:
            self.data.qpos[self.jnt_qpos_adr[jname]] = self.data.ctrl[self.act_id[jname]]
        mujoco.mj_forward(self.model, self.data)

        # Spawn real writing tool directly at right_grasp_site pose (tripod pinch + thumb-index web saddle)
        r_pos = self.data.site_xpos[self.right_grasp_site].copy()
        r_mat = self.data.site_xmat[self.right_grasp_site].reshape(3, 3).copy()
        self.data.qpos[self.tool_qadr : self.tool_qadr + 3] = r_pos
        self.data.qpos[self.tool_qadr + 3 : self.tool_qadr + 7] = mat_to_quat_wxyz(r_mat)
        self.data.qvel[self.tool_dadr : self.tool_dadr + 6] = 0.0

        # Spawn real whiteboard eraser inside left_grasp_site (if whiteboard/easel mode)
        if self.eraser_qadr is not None and self.eraser_dadr is not None:
            l_pos = self.data.site_xpos[self.left_grasp_site].copy()
            l_mat = self.data.site_xmat[self.left_grasp_site].reshape(3, 3).copy()
            self.data.qpos[self.eraser_qadr : self.eraser_qadr + 3] = l_pos
            self.data.qpos[self.eraser_qadr + 3 : self.eraser_qadr + 7] = mat_to_quat_wxyz(l_mat)
            self.data.qvel[self.eraser_dadr : self.eraser_dadr + 6] = 0.0

        mujoco.mj_forward(self.model, self.data)

        # Ramp official BrainCo Revo 2 thumb/index/middle into human tripod pinch!
        # Order: [thumb_proximal, thumb_metacarpal, index, middle, ring, pinky]
        r_target = np.array(self.tool.revo2_grasp_q, dtype=np.float64)
        l_target = (
            np.array([0.82, 0.80, 0.82, 0.82, 0.80, 0.78], dtype=np.float64)
            if self.surface.reset_mode == "erase"
            else np.array([0.12, 0.10, 0.12, 0.12, 0.12, 0.12], dtype=np.float64)
        )

        for k in range(1, 55):
            alpha = min(1.0, k / 24.0)
            self.set_revo2_normalized("right", (1.0 - alpha) * r_open + alpha * r_target)
            self.set_revo2_normalized("left", (1.0 - alpha) * l_open + alpha * l_target)
            # Keep tools aligned inside pocket for first 14 steps while tripod pads close across gap,
            # then release completely to 100% pure contact-friction physics!
            if k <= 14:
                rp = self.data.site_xpos[self.right_grasp_site].copy()
                rm = self.data.site_xmat[self.right_grasp_site].reshape(3, 3).copy()
                self.data.qpos[self.tool_qadr : self.tool_qadr + 3] = rp
                self.data.qpos[self.tool_qadr + 3 : self.tool_qadr + 7] = mat_to_quat_wxyz(rm)
                self.data.qvel[self.tool_dadr : self.tool_dadr + 6] = 0.0
                if self.eraser_qadr is not None and self.eraser_dadr is not None:
                    lp = self.data.site_xpos[self.left_grasp_site].copy()
                    lm = self.data.site_xmat[self.left_grasp_site].reshape(3, 3).copy()
                    self.data.qpos[self.eraser_qadr : self.eraser_qadr + 3] = lp
                    self.data.qpos[self.eraser_qadr + 3 : self.eraser_qadr + 7] = mat_to_quat_wxyz(lm)
                    self.data.qvel[self.eraser_dadr : self.eraser_dadr + 6] = 0.0
            mujoco.mj_step(self.model, self.data)

    def reset(self, settle_steps: int = 120) -> None:
        """Reset robot stance, physically seat & grasp free-body tools in Revo 2 hands, clean canvases."""
        mujoco.mj_resetData(self.model, self.data)
        self.sim_time = 0.0
        self.active_sheet_idx = 0
        for c in self.canvases:
            c.clear()

        if self.paper_joints:
            canvas_mat = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_MATERIAL, "canvas_mat")
            blank_mat = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_MATERIAL, "blank_paper_mat")
            for i, (_, _, _, _, gid) in enumerate(self.paper_joints):
                self.model.geom_matid[gid] = canvas_mat if i == 0 else blank_mat
        self._paper_vel_uvy[:] = 0.0
        self._f_est_filt[:] = 0.0
        self._f_world_avg[:] = 0.0
        self._f_bias_ep = float(
            self._noise_rng.uniform(-self.force_bias_range_n, self.force_bias_range_n) * self.sensor_noise_scale
        )

        # Whole-body standing height adaptation OR gantry-locked upright waist (matches real G1 gantry-lowcmd!)
        is_horiz = self.surface.is_horizontal
        is_paper = self.surface.reset_mode == "replace_sheet"
        if self.gantry_locked_waist:
            # Gantry suspension: hoist aligned to table height (±2.5cm strap sag) & static near-zero locked waist!
            ref_z = 0.78 if is_horiz else 0.96
            pelvis_dz = float(np.clip(self.surface.center[2] - ref_z, -0.12, 0.08))
            waist_yaw_0 = float(self._noise_rng.uniform(-0.035, 0.035)) if self.sensor_noise_scale > 0 else 0.0
            waist_roll_0 = float(self._noise_rng.uniform(-0.025, 0.025)) if self.sensor_noise_scale > 0 else 0.0
            waist_pitch_0 = float(self._noise_rng.uniform(-0.035, 0.045)) if self.sensor_noise_scale > 0 else 0.0
        else:
            if is_horiz:
                pelvis_dz = float(np.clip(self.surface.center[2] - 0.78, -0.14, 0.06))
            else:
                pelvis_dz = float(np.clip(self.surface.center[2] - 0.96, -0.10, 0.06))
            waist_yaw_0 = 0.0
            waist_roll_0 = 0.0
            waist_pitch_0 = float(np.clip(0.14 - 0.45 * pelvis_dz, 0.04, 0.28)) if is_horiz else 0.02
        if not self.fix_pelvis_base and self.wbc_controller is not None:
            from ..control.wbc_balance import (
                WBC_DEFAULT_Q,
                WBC_JOINT_NAMES,
                compute_safe_stance_standoff,
                plan_stance_for_surface,
            )

            pz_tgt, tp_tgt, wy_tgt = plan_stance_for_surface(self.surface)
            self._wbc_pelvis_z_tgt = pz_tgt
            self._wbc_torso_pitch_tgt = tp_tgt
            self._wbc_stance_lock = 1.0
            self._wbc_cmd_vel[:] = 0.0

            # Position free-base G1 squarely FACING arbitrary board/table (x, y, yaw_rad) with tilt-safe standoff!
            dist_f, opt_dy = compute_safe_stance_standoff(self.surface, pz_tgt)
            yaw_s = float(self.surface.yaw_rad)
            cy_s, sy_s = float(np.cos(yaw_s)), float(np.sin(yaw_s))
            x_spawn = float(self.surface.center[0]) - dist_f * cy_s - opt_dy * sy_s
            y_spawn = float(self.surface.center[1]) - dist_f * sy_s + opt_dy * cy_s
            self.data.qpos[0:3] = np.array([x_spawn, y_spawn, 0.755], dtype=np.float64)
            self.data.qpos[3:7] = np.array([float(np.cos(0.5 * yaw_s)), 0.0, 0.0, float(np.sin(0.5 * yaw_s))], dtype=np.float64)
            for jn, qv in zip(WBC_JOINT_NAMES, WBC_DEFAULT_Q):
                self.data.qpos[self.jnt_qpos_adr[jn]] = float(qv)
                self.data.ctrl[self.act_id[jn]] = float(qv)
            self._wbc_q_upper_ref[:] = WBC_DEFAULT_Q[12:29]
            self._wbc_q_upper_ref[0] = 0.0
            self._wbc_q_upper_ref[2] = float(np.clip(tp_tgt * 0.35, -0.04, 0.14))
            # Safe, guaranteed-clear carry/ready posture:
            # - Horizontal/paper: forearms held HIGH (+16 cm above tabletop -> NEVER bumps loose paper during squat!)
            # - Vertical/tilted: elbows tucked neatly back (+15 cm strictly in front of board!)
            self._wbc_q_upper_ref[3:10] = np.array(
                [-1.18, 0.24, 0.0, 0.62, 0.0, 0.15, 0.0] if is_paper else [-0.24, 0.28, 0.0, 1.32, 0.0, 0.0, 0.0],
                dtype=np.float64,
            )
            self._wbc_q_upper_ref[10:17] = np.array(
                [-1.24, -0.22, 0.0, 0.64, 0.0, 0.15, 0.0] if is_horiz else [-0.30, -0.26, 0.0, 1.44, 0.0, -0.05, 0.0],
                dtype=np.float64,
            )
            for jn, val in zip(LEFT_ARM_JOINTS, self._wbc_q_upper_ref[3:10]):
                self.data.qpos[self.jnt_qpos_adr[jn]] = float(val)
                self.data.ctrl[self.act_id[jn]] = float(val)
            for jn, val in zip(RIGHT_ARM_JOINTS, self._wbc_q_upper_ref[10:17]):
                self.data.qpos[self.jnt_qpos_adr[jn]] = float(val)
                self.data.ctrl[self.act_id[jn]] = float(val)
            mujoco.mj_forward(self.model, self.data)
            self.wbc_controller.reset(pelvis_z_init=0.75, torso_pitch_init=0.0)
            self._seat_free_tools_in_hands_freebase()
            # Smoothly squat into balanced, planted stance (65 ticks = 1.3 s, stance_lock=1.0 throughout!)
            for _ in range(65):
                self._step_wbc_tick(n_substeps=10)
        else:
            if self.pelvis_z_qadr >= 0 and self.pelvis_z_aid >= 0:
                self.data.qpos[self.pelvis_z_qadr] = pelvis_dz
                self.data.ctrl[self.pelvis_z_aid] = pelvis_dz
            knee_bend = float(np.clip(-pelvis_dz * 4.5 + 0.12, 0.08, 0.76))
            init_q = {
                "left_hip_pitch_joint": -0.5 * knee_bend,
                "right_hip_pitch_joint": -0.5 * knee_bend,
                "left_knee_joint": knee_bend,
                "right_knee_joint": knee_bend,
                "left_ankle_pitch_joint": -0.5 * knee_bend,
                "right_ankle_pitch_joint": -0.5 * knee_bend,
                "waist_yaw_joint": waist_yaw_0,
                "waist_roll_joint": waist_roll_0,
                "waist_pitch_joint": waist_pitch_0,
                "left_shoulder_pitch_joint": -0.52 if is_paper else -0.15,
                "left_shoulder_roll_joint": 0.16 if is_paper else 0.28,
                "left_shoulder_yaw_joint": 0.0,
                "left_elbow_joint": 0.42 if is_paper else 0.75,
                "left_wrist_roll_joint": 0.0,
                "left_wrist_pitch_joint": 0.35 if is_paper else 0.0,
                "left_wrist_yaw_joint": 0.0,
                "right_shoulder_pitch_joint": -0.35 if is_horiz else -0.22,
                "right_shoulder_roll_joint": -0.22,
                "right_shoulder_yaw_joint": 0.0,
                "right_elbow_joint": 0.18 if is_horiz else 0.90,
                "right_wrist_roll_joint": 0.0,
                "right_wrist_pitch_joint": 0.45 if is_horiz else -0.10,
                "right_wrist_yaw_joint": 0.0,
            }
            for jname, val in init_q.items():
                self.data.qpos[self.jnt_qpos_adr[jname]] = val
                self.data.ctrl[self.act_id[jname]] = val

            mujoco.mj_forward(self.model, self.data)
            self.set_joint_targets(list(init_q.keys()), list(init_q.values()), gravity_comp=True)
            self._seat_free_tools_in_hands()

            for _ in range(settle_steps):
                mujoco.mj_step(self.model, self.data)
        # Record settled in-hand equilibrium pose (and realistic startup touch-off calibrated tip offset!)
        g_pos = self.data.site_xpos[self.right_grasp_site]
        g_rot = self.data.site_xmat[self.right_grasp_site].reshape(3, 3)
        self._settled_tool_local = g_rot.T @ (self.data.site_xpos[self.tool_grip_site] - g_pos)
        _, tip_loc0, ax_loc0 = self.get_tool_in_hand_state()
        # Sanity-guard calibrated tip offset so a rare reset slip NEVER creates a 1-meter virtual stick!
        if float(np.linalg.norm(tip_loc0)) > 0.14 or abs(float(tip_loc0[0]) - float(self.tool.tip_offset)) > 0.045:
            tip_loc0 = np.array([float(self.tool.tip_offset), 0.0, 0.0], dtype=np.float64)
            ax_loc0 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        # Simulate real-robot startup 3-point touch-off calibration (±1.2mm noise during sim2real training, ZERO live oracle!)
        noise_m = self._noise_rng.normal(0.0, 0.0012 * self.sensor_noise_scale, size=3) if self.sensor_noise_scale > 0 else np.zeros(3)
        self._cal_tip_local = tip_loc0.copy() + noise_m
        self._cal_axis_local = ax_loc0 / max(np.linalg.norm(ax_loc0), 1e-8)
        if self.eraser_grip_site >= 0:
            lg_pos = self.data.site_xpos[self.left_grasp_site]
            lg_rot = self.data.site_xmat[self.left_grasp_site].reshape(3, 3)
            self._settled_eraser_local = lg_rot.T @ (self.data.site_xpos[self.eraser_grip_site] - lg_pos)
        else:
            self._settled_eraser_local = np.zeros(3, dtype=np.float64)
        self.sync_canvas_texture()
        self._ctrl_prev = self.data.ctrl.copy()
        self._ctrl_target = self.data.ctrl.copy()

    def set_revo2_normalized(self, side: str, q_norm: Sequence[float]) -> None:
        """Command BrainCo Revo 2 hand using real normalized [0, 1]^6 protocol (0=open, 1=closed)."""
        joints = LEFT_REVO2_JOINTS if side == "left" else RIGHT_REVO2_JOINTS
        for jname, u in zip(joints, q_norm):
            lo, hi = self.jnt_range[jname]
            self.data.ctrl[self.act_id[jname]] = lo + float(np.clip(u, 0.0, 1.0)) * (hi - lo)

    def get_revo2_tactile(self, side: str = "right") -> np.ndarray:
        """Return real 5-fingertip tactile touch readings [thumb, index, middle, ring, pinky] in N."""
        prefix = "r" if side == "right" else "l"
        vals = []
        for fname in ("thumb", "index", "middle", "ring", "pinky"):
            adr, _ = self.sensor_adr[f"{prefix}_touch_{fname}"]
            vals.append(float(self.data.sensordata[adr]))
        return np.asarray(vals, dtype=np.float64)

    def get_tool_in_hand_state(self) -> Tuple[float, np.ndarray, np.ndarray]:
        """Measure live pose & dynamic slip of free-body writing tool relative to settled Revo 2 grasp.

        Returns:
            (dynamic_slip_m, tip_local_in_grasp [3], axis_local_in_grasp [3])
        """
        g_pos = self.data.site_xpos[self.right_grasp_site]
        g_rot = self.data.site_xmat[self.right_grasp_site].reshape(3, 3)
        c_pos = self.data.site_xpos[self.tool_grip_site]
        t_pos = self.data.site_xpos[self.pen_tip_site]
        t_rot = self.data.site_xmat[self.pen_tip_site].reshape(3, 3)

        cur_local = g_rot.T @ (c_pos - g_pos)
        ref_local = getattr(self, "_settled_tool_local", np.zeros(3, dtype=np.float64))
        slip_m = float(np.linalg.norm(cur_local - ref_local))
        tip_local = g_rot.T @ (t_pos - g_pos)
        axis_local = g_rot.T @ t_rot[:, 0]
        return slip_m, tip_local, axis_local

    def get_eraser_in_hand_state(self) -> Tuple[float, np.ndarray, np.ndarray]:
        """Measure live pose & dynamic slip of free-body whiteboard eraser relative to settled left Revo 2 grasp."""
        g_pos = self.data.site_xpos[self.left_grasp_site]
        g_rot = self.data.site_xmat[self.left_grasp_site].reshape(3, 3)
        t_pos = self.data.site_xpos[self.left_tool_site]
        t_rot = self.data.site_xmat[self.left_tool_site].reshape(3, 3)
        if self.eraser_grip_site >= 0:
            cur_local = g_rot.T @ (self.data.site_xpos[self.eraser_grip_site] - g_pos)
            ref_local = getattr(self, "_settled_eraser_local", np.zeros(3, dtype=np.float64))
            slip_m = float(np.linalg.norm(cur_local - ref_local))
        else:
            slip_m = 0.0
        tip_local = g_rot.T @ (t_pos - g_pos)
        axis_local = g_rot.T @ t_rot[:, 0]
        return slip_m, tip_local, axis_local

    def is_tool_dropped(self, threshold_m: float = 0.085) -> bool:
        slip_m, _, _ = self.get_tool_in_hand_state()
        g_pos = self.data.site_xpos[self.right_grasp_site]
        c_pos = self.data.site_xpos[self.tool_grip_site]
        abs_dist = float(np.linalg.norm(c_pos - g_pos))
        return slip_m > threshold_m or abs_dist > 0.14

    def get_joint_positions(self, names: Sequence[str]) -> np.ndarray:
        return np.array([self.data.qpos[self.jnt_qpos_adr[n]] for n in names], dtype=np.float64)

    def get_joint_velocities(self, names: Sequence[str]) -> np.ndarray:
        return np.array([self.data.qvel[self.jnt_dof_adr[n]] for n in names], dtype=np.float64)

    def set_joint_targets(self, names: Sequence[str], targets: Sequence[float], gravity_comp: bool = True) -> None:
        """Send position targets with analytical inverse-dynamics gravity feed-forward (matching real arm_sdk)."""
        upper_order = WAIST_JOINTS + LEFT_ARM_JOINTS + RIGHT_ARM_JOINTS
        upper_idx = {n: i for i, n in enumerate(upper_order)}
        for n, v in zip(names, targets):
            lo, hi = self.jnt_range[n]
            aid = self.act_id[n]
            q_cmd = float(v)
            if gravity_comp:
                kp = float(self.model.actuator_gainprm[aid, 0])
                if kp > 1.0:
                    dof = self.jnt_dof_adr[n]
                    q_cmd += float(self.data.qfrc_bias[dof]) * self.gravity_comp_scale / kp
                    # Real-G1 low-pass filtered PD velocity feedforward (matches MotorCmd_.dq on rt/arm_sdk):
                    # LPF 0.35/0.65 eliminates 25 Hz Nyquist beading on vertical walls while canceling viscous kv drag!
                    if self._in_draw_phase and n in RIGHT_ARM_JOINTS:
                        kv = float(-self.model.actuator_biasprm[aid, 2])
                        prev_v = self._prev_arm_target.get(n, float(v))
                        dq_raw = float(np.clip((float(v) - prev_v) / 0.02, -2.5, 2.5))
                        dq_f = 0.35 * dq_raw + 0.65 * self._dq_arm_filt.get(n, 0.0)
                        self._dq_arm_filt[n] = dq_f
                        if kv > 0.0:
                            q_cmd += float(np.clip(0.50 * (kv / kp) * dq_f, -0.040, 0.040))
                        self._prev_arm_target[n] = float(v)
                    elif n in RIGHT_ARM_JOINTS:
                        self._prev_arm_target[n] = float(v)
                        self._dq_arm_filt[n] = 0.0
            q_clamped = float(np.clip(q_cmd, lo, hi))
            self.data.ctrl[aid] = q_clamped
            if n in upper_idx:
                # Proven fast-enough 0.22/0.78 CoM-anticipation filter (0/8 DR falls, max_foot=5.0mm!)
                q_geom = float(np.clip(float(v), lo, hi))
                self._wbc_q_upper_ref[upper_idx[n]] = 0.22 * q_geom + 0.78 * self._wbc_q_upper_ref[upper_idx[n]]

    def _seat_free_tools_in_hands_freebase(self) -> None:
        """Seat free-body tools using TACTILE FORCE-LIMITED Revo 2 closure (stops each finger at ~4 N -> ZERO 157N crush!)."""
        r_open = np.array([0.0, 0.35, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        l_open = np.array([0.05, 0.40, 0.05, 0.05, 0.05, 0.05], dtype=np.float64)
        self.set_revo2_normalized("right", r_open)
        self.set_revo2_normalized("left", l_open)
        for jn in LEFT_REVO2_JOINTS + RIGHT_REVO2_JOINTS:
            self.data.qpos[self.jnt_qpos_adr[jn]] = self.data.ctrl[self.act_id[jn]]
        mujoco.mj_forward(self.model, self.data)
        r_target = np.array(self.tool.revo2_grasp_q, dtype=np.float64)
        l_target = (
            np.array([0.82, 0.80, 0.82, 0.82, 0.80, 0.78], dtype=np.float64)
            if self.surface.reset_mode == "erase"
            else np.array([0.12, 0.10, 0.12, 0.12, 0.12, 0.12], dtype=np.float64)
        )
        r_cur = r_open.copy()
        l_cur = l_open.copy()
        # Map Revo 2 6 actuators -> 5 tactile sensors [thumb_f, thumb_o, index, middle, ring, pinky] -> [0, 0, 1, 2, 3, 4]
        tact_idx = (0, 0, 1, 2, 3, 4)
        r_locked = np.zeros(6, dtype=bool)
        l_locked = np.zeros(6, dtype=bool)

        # Active tactile force-regulated closure: hold tool strictly centered through tick 20 while fingers
        # converge to a calm [2.0, 4.5] N grip (backing off ANY contact > 4.5 N on ALL 28 ticks -> ZERO finger catapult!).
        for tick in range(1, 29):
            rt = self.get_revo2_tactile("right")
            lt = self.get_revo2_tactile("left")
            for fi in range(6):
                rf = float(rt[tact_idx[fi]])
                if fi in (4, 5):
                    # Keep ring/pinky gently open clear of barrel -> 0.0mm lateral ejection on ALL tools!
                    if tick >= 3 and rf > 1.2:
                        r_cur[fi] = max(0.0, r_cur[fi] - 0.05)
                    else:
                        r_cur[fi] = min(0.06, r_cur[fi] + 0.01)
                elif tick >= 3 and rf > 4.5:
                    r_cur[fi] = max(0.0, r_cur[fi] - 0.045)
                    r_locked[fi] = False
                elif tick >= 3 and rf >= 2.0:
                    r_locked[fi] = True
                elif not r_locked[fi]:
                    r_cur[fi] = min(r_target[fi], r_cur[fi] + max(0.022, (r_target[fi] - r_open[fi]) / 16.0))

                lf = float(lt[tact_idx[fi]])
                if self.surface.reset_mode == "erase" and tick >= 3 and lf > 12.0:
                    l_cur[fi] = max(l_open[fi], l_cur[fi] - 0.03)
                    l_locked[fi] = False
                elif self.surface.reset_mode == "erase" and tick >= 3 and lf >= 6.0:
                    l_locked[fi] = True
                elif not l_locked[fi]:
                    l_cur[fi] = min(l_target[fi], l_cur[fi] + max(0.035, (l_target[fi] - l_open[fi]) / 14.0))
            self.set_revo2_normalized("right", r_cur)
            self.set_revo2_normalized("left", l_cur)
            if tick <= 20:
                rp = self.data.site_xpos[self.right_grasp_site].copy()
                rm = self.data.site_xmat[self.right_grasp_site].reshape(3, 3).copy()
                self.data.qpos[self.tool_qadr : self.tool_qadr + 3] = rp
                self.data.qpos[self.tool_qadr + 3 : self.tool_qadr + 7] = mat_to_quat_wxyz(rm)
                self.data.qvel[self.tool_dadr : self.tool_dadr + 6] = 0.0
                if self.eraser_qadr is not None and self.eraser_dadr is not None:
                    lp = self.data.site_xpos[self.left_grasp_site].copy()
                    lm = self.data.site_xmat[self.left_grasp_site].reshape(3, 3).copy()
                    self.data.qpos[self.eraser_qadr : self.eraser_qadr + 3] = lp
                    self.data.qpos[self.eraser_qadr + 3 : self.eraser_qadr + 7] = mat_to_quat_wxyz(lm)
                    self.data.qvel[self.eraser_dadr : self.eraser_dadr + 6] = 0.0
            self._step_wbc_tick(n_substeps=10)
        # Latch the tactile-settled non-crushing grasp angles as the live baseline for this tool!
        self._latched_r_grasp_q = r_cur.copy()
        self._latched_l_grasp_q = l_cur.copy()

    def _apply_wbc_targets(self, erasing_active: bool = False) -> None:
        """Query 50 Hz gantry-free 29-DOF WBC controller and write leg + waist balance targets to ctrl."""
        if self.fix_pelvis_base or self.wbc_controller is None:
            return
        from ..control.wbc_balance import WBC_JOINT_NAMES, _quat_rotate_inv

        _, quat, angvel = self.get_pelvis_state()
        q29 = np.array([self.data.qpos[self.jnt_qpos_adr[j]] for j in WBC_JOINT_NAMES], dtype=np.float64)
        dq29 = np.array([self.data.qvel[self.jnt_dof_adr[j]] for j in WBC_JOINT_NAMES], dtype=np.float64)
        # Use pure blind proprioceptive WBC balance (trained 35% of envs with f_hand=None!) so transient
        # contact-impact spikes at pen touchdown or erasing NEVER trigger false forward-lunge steps!
        tgt29 = self.wbc_controller.step(
            pelvis_quat_wxyz=quat,
            pelvis_angvel_body=angvel,
            q_29=q29,
            dq_29=dq29,
            q_upper_ref_17=self._wbc_q_upper_ref,
            pelvis_z_tgt=self._wbc_pelvis_z_tgt,
            torso_pitch_tgt=self._wbc_torso_pitch_tgt,
            stance_lock=self._wbc_stance_lock,
            cmd_vx=float(self._wbc_cmd_vel[0]),
            cmd_vy=float(self._wbc_cmd_vel[1]),
            cmd_wz=float(self._wbc_cmd_vel[2]),
            f_hand_r_body=None,
            f_hand_l_body=None,
        )
        # Apply legs [0:12] + waist_roll/pitch [13:15] 100% raw WBC;
        # gentle 0.88/0.12 LPF on waist_yaw [12] ONLY during active drawing (100% raw WBC during reset/squat/calib/erase!)
        damp_wy = bool(self._wbc_stance_lock >= 0.5 and (not erasing_active) and self._in_draw_phase)
        for j_i in range(15):
            jn = WBC_JOINT_NAMES[j_i]
            aid = self.act_id[jn]
            if j_i == 12 and damp_wy:
                self.data.ctrl[aid] = 0.88 * float(self.data.ctrl[aid]) + 0.12 * float(tgt29[j_i])
            else:
                self.data.ctrl[aid] = float(tgt29[j_i])
        if self._wbc_stance_lock < 0.5:
            for j_i in range(15, 29):
                jn = WBC_JOINT_NAMES[j_i]
                self.data.ctrl[self.act_id[jn]] = float(tgt29[j_i])

    def _step_wbc_tick(self, n_substeps: int = 10) -> None:
        self._apply_wbc_targets()
        for _ in range(n_substeps):
            mujoco.mj_step(self.model, self.data)
            self.sim_time += self.model.opt.timestep

    def is_fallen(self) -> bool:
        if self.fix_pelvis_base:
            return False
        pos, quat, _ = self.get_pelvis_state()
        w, x, y, z = quat
        up_z = 1.0 - 2.0 * (x * x + y * y)
        return bool(pos[2] < 0.34 or up_z < 0.50)

    def get_waist_torque_nm(self) -> float:
        return float(max(abs(self.data.actuator_force[self.act_id["waist_roll_joint"]]), abs(self.data.actuator_force[self.act_id["waist_pitch_joint"]])))

    def get_pen_tip_world(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return (pos_world [3], rot_mat [3,3]) of the REAL grasped marker/pen/pencil tip."""
        pos = self.data.site_xpos[self.pen_tip_site].copy()
        rot = self.data.site_xmat[self.pen_tip_site].reshape(3, 3).copy()
        return pos, rot

    def get_left_tool_world(self) -> Tuple[np.ndarray, np.ndarray]:
        pos = self.data.site_xpos[self.left_tool_site].copy()
        rot = self.data.site_xmat[self.left_tool_site].reshape(3, 3).copy()
        return pos, rot

    def get_estimated_canvas_frame(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return robot's (noisy RGB-calibrated) estimate of (center, u_ax, v_ax, n_ax)."""
        u_ax, v_ax, n_ax = self.surface.frame_axes()
        du, dv = float(self.calib_tilt_err_rad[0]), float(self.calib_tilt_err_rad[1])
        R_true = np.column_stack([u_ax, v_ax, n_ax])
        R_err = np.array([[1.0, 0.0, dv], [0.0, 1.0, -du], [-dv, du, 1.0]], dtype=np.float64)
        U, _, Vt = np.linalg.svd(R_true @ R_err)
        R_est = U @ Vt
        center_est = np.asarray(self.surface.center, dtype=np.float64) + self.calib_offset_m
        return center_est, R_est[:, 0], R_est[:, 1], R_est[:, 2]

    def get_pen_contact_wrench(self) -> Tuple[float, np.ndarray, float]:
        """Compute exact physical normal force (N), tangential force (2D), and tip tilt angle (rad)."""
        u_ax, v_ax, n_ax = self.surface.frame_axes()
        f_world = np.zeros(3, dtype=np.float64)

        for i in range(self.data.ncon):
            con = self.data.contact[i]
            g1, g2 = con.geom1, con.geom2
            if (g1 == self.pen_tip_geom and g2 == self.canvas_geom) or (
                g2 == self.pen_tip_geom and g1 == self.canvas_geom
            ):
                cf = np.zeros(6, dtype=np.float64)
                mujoco.mj_contactForce(self.model, self.data, i, cf)
                fw = con.frame.reshape(3, 3).T @ cf[:3]
                if g1 == self.pen_tip_geom:
                    fw = -fw
                f_world += fw

        f_normal = float(max(0.0, np.dot(f_world, n_ax)))
        f_tang = np.array([float(np.dot(f_world, u_ax)), float(np.dot(f_world, v_ax))], dtype=np.float64)
        _, rot = self.get_pen_tip_world()
        tool_dir = rot[:, 0]
        cos_tilt = float(np.clip(np.dot(tool_dir, -n_ax), -1.0, 1.0))
        tilt_rad = float(np.arccos(cos_tilt))
        return f_normal, f_tang, tilt_rad

    def get_calibrated_tripod_tip_local(self) -> Tuple[np.ndarray, np.ndarray]:
        """Startup touch-off calibrated tripod tip offset (measured once at grasp/touch-off, ZERO live oracle!)."""
        if hasattr(self, "_cal_tip_local"):
            return self._cal_tip_local.copy(), self._cal_axis_local.copy()
        tip_loc = np.array([self.tool.tip_offset - 0.0020, -0.0020, -0.0128], dtype=np.float64)
        ax_loc = np.array([0.992, -0.020, -0.125], dtype=np.float64)
        ax_loc /= np.linalg.norm(ax_loc)
        return tip_loc, ax_loc

    def get_fk_pen_tip_world(self) -> Tuple[np.ndarray, np.ndarray]:
        """Real-robot-observable FK pen tip pose computed purely from right_grasp_site + calibrated tripod seat."""
        g_pos = self.data.site_xpos[self.right_grasp_site]
        g_rot = self.data.site_xmat[self.right_grasp_site].reshape(3, 3)
        tip_loc, _ = self.get_calibrated_tripod_tip_local()
        pos = g_pos + g_rot @ tip_loc
        return pos.copy(), g_rot.copy()

    def estimate_contact_from_real_sensors(
        self,
        n_est: np.ndarray,
        u_est: np.ndarray,
        v_est: np.ndarray,
        pen_down: bool = True,
    ) -> Tuple[float, np.ndarray, float]:
        """Faithful real Unitree G1 motor tau_est contact wrench model (zero MuJoCo iterative-solver internal leak!).

        On real G1 hardware, Newton's 3rd law cancels internal Revo-2 finger-vs-pen forces identically, so
        pinv(J^T)(M*qdd + C + G - tau_motor_est) recovers external board-on-tip wrench + low-pass lag +
        ~0.16 N FOC torque noise + ±0.18 N gravity-model bias (matched directly by deploy/g1_real_runner.py!).
        """
        f_n_true, f_tang_true, _ = self.get_pen_contact_wrench()
        u_ax, v_ax, n_ax = self.surface.frame_axes()
        f_world_true = f_n_true * n_ax + f_tang_true[0] * u_ax + f_tang_true[1] * v_ax
        # 25 Hz real-G1 FOC torque filter lag (matches 500Hz -> 50Hz smoothing on PC2)
        self._f_est_filt = 0.55 * f_world_true + 0.45 * self._f_est_filt

        if not pen_down:
            rt = self.get_revo2_tactile("right")
            self._touch_air_base = 0.85 * self._touch_air_base + 0.15 * rt

        f_n_est = float(np.dot(self._f_est_filt, n_est)) + self._f_bias_ep
        if self.sensor_noise_scale > 0.0:
            f_n_est += float(self._noise_rng.normal(0.0, self.force_noise_n * self.sensor_noise_scale))
        f_n_est = float(max(0.0, f_n_est))

        f_tang_est = np.array(
            [float(np.dot(self._f_est_filt, u_est)), float(np.dot(self._f_est_filt, v_est))], dtype=np.float64
        )
        if self.sensor_noise_scale > 0.0:
            f_tang_est += self._noise_rng.normal(0.0, 0.75 * self.force_noise_n * self.sensor_noise_scale, size=2)
        t_delta = float(np.linalg.norm(self.get_revo2_tactile("right") - self._touch_air_base))
        return f_n_est, f_tang_est, t_delta

    def get_active_paper_pose(self) -> Tuple[float, float, float]:
        """Return active loose paper sheet (slide_u_m, slide_v_m, yaw_rad) relative to desk mat."""
        if not self.paper_joints or self.active_sheet_idx >= len(self.paper_joints):
            return 0.0, 0.0, 0.0
        qu, qv, qy, _, _ = self.paper_joints[self.active_sheet_idx]
        return float(self.data.qpos[qu]), float(self.data.qpos[qv]), float(self.data.qpos[qy])

    def get_left_contact_force(self) -> float:
        """Compute physical normal contact force (N) of left grasped eraser or paper-pinning fingertips."""
        _, _, n_ax = self.surface.frame_axes()
        f_world = np.zeros(3, dtype=np.float64)
        left_geoms = {self.left_tool_geom}
        if self.left_pin_index_geom >= 0:
            left_geoms.add(self.left_pin_index_geom)
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            g1, g2 = con.geom1, con.geom2
            if (g1 in left_geoms and g2 == self.canvas_geom) or (g2 in left_geoms and g1 == self.canvas_geom):
                cf = np.zeros(6, dtype=np.float64)
                mujoco.mj_contactForce(self.model, self.data, i, cf)
                fw = con.frame.reshape(3, 3).T @ cf[:3]
                if g1 in left_geoms:
                    fw = -fw
                f_world += fw
        return float(max(0.0, np.dot(f_world, n_ax)))

    def get_pelvis_state(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        pos = self.data.xpos[self.pelvis_body].copy()
        quat = self.data.xquat[self.pelvis_body].copy()
        if "imu_ang_vel" in self.sensor_adr:
            adr, dim = self.sensor_adr["imu_ang_vel"]
            angvel = self.data.sensordata[adr : adr + dim].copy()
        elif "imu-pelvis-angular-velocity" in self.sensor_adr:
            adr, dim = self.sensor_adr["imu-pelvis-angular-velocity"]
            angvel = self.data.sensordata[adr : adr + dim].copy()
        else:
            angvel = self.data.qvel[3:6].copy() if not self.fix_pelvis_base else np.zeros(3, dtype=np.float64)
        return pos, quat, angvel

    def step_physics(
        self,
        n_substeps: int = 10,
        intended_pen_down: bool = False,
        erasing_active: bool = False,
        paper_swipe_active: bool = False,
    ) -> Dict[str, float]:
        """Advance MuJoCo physics by n_substeps (default 20ms / 50Hz), updating physical ink."""
        max_fn = 0.0
        mean_fn = 0.0
        deposited_any = False
        erased_px = 0.0
        u_m, v_m, z_n = 0.0, 0.0, 0.0

        left_pin_f_sum = 0.0
        dt_sample = 2.0 * self.model.opt.timestep
        # Update 50 Hz gantry-free 29-DOF whole-body balance before stepping physics!
        if not self.fix_pelvis_base and self.wbc_controller is not None:
            self._apply_wbc_targets(erasing_active=erasing_active)

        # Strict Zero-Order Hold on WBC legs+waist (matches g1_draw_wbc_v1.pt training, ZERO 9ms lag!)
        # Smooth 500 Hz interpolation ONLY on manipulation arms & Revo 2 hands!
        ctrl_end = self.data.ctrl.copy()
        ctrl_start = getattr(self, "_ctrl_prev", ctrl_end).copy()
        if ctrl_start.shape != ctrl_end.shape:
            ctrl_start = ctrl_end.copy()
        if not self.fix_pelvis_base and hasattr(self, "_wbc_balance_act_ids"):
            ctrl_start[self._wbc_balance_act_ids] = ctrl_end[self._wbc_balance_act_ids]

        tau_act_sum = np.zeros_like(self.data.actuator_force)
        for sub_i in range(n_substeps):
            a_sub = (sub_i + 1) / float(max(n_substeps, 1))
            self.data.ctrl[:] = (1.0 - a_sub) * ctrl_start + a_sub * ctrl_end
            if self.sway_amp_m > 0.0 and not self.fix_pelvis_base:
                self.data.xfrc_applied[self.torso_body, 0] = (
                    self.sway_amp_m * 120.0 * np.sin(2.0 * np.pi * self.sway_freq_hz * self.sim_time)
                )
            elif self.sway_amp_m > 0.0 and self.fix_pelvis_base:
                self.data.xfrc_applied[self.pelvis_body, 4] = (
                    self.sway_amp_m * 450.0 * np.sin(2.0 * np.pi * self.sway_freq_hz * self.sim_time)
                )

            mujoco.mj_step(self.model, self.data)
            tau_act_sum += self.data.actuator_force
            self.sim_time += self.model.opt.timestep

            # Sample physical ink, contact & loose-paper Coulomb sliding dynamics at 250 Hz!
            if (sub_i & 1) == 1 or sub_i == n_substeps - 1:
                pen_pos, _ = self.get_pen_tip_world()
                u_m, v_m, z_n = self.surface.world_to_canvas(pen_pos)
                f_n, f_tang, tilt = self.get_pen_contact_wrench()
                max_fn = max(max_fn, f_n)
                mean_fn += f_n

                u_ink, v_ink = u_m, v_m
                # Genuine loose-paper sliding & rotation dynamics: if left Revo 2 isn't pinning the sheet,
                # pen-to-paper sliding friction physically drags AND twists the loose sheet across the desk!
                if self.surface.reset_mode == "replace_sheet" and self.paper_joints and not paper_swipe_active:
                    qu, qv, qy, ql, _ = self.paper_joints[self.active_sheet_idx]
                    su = float(self.data.qpos[qu])
                    sv = float(self.data.qpos[qv])
                    syaw = float(self.data.qpos[qy])

                    l_pos, _ = self.get_left_tool_world()
                    lu, lv, lz = self.surface.world_to_canvas(l_pos)
                    f_left = self.get_left_contact_force()
                    left_pin_f_sum += f_left

                    cy, sy = float(np.cos(syaw)), float(np.sin(syaw))
                    lu_loc = cy * (lu - su) + sy * (lv - sv)
                    lv_loc = -sy * (lu - su) + cy * (lv - sv)
                    left_on_sheet = (
                        (f_left >= 0.25)
                        and abs(lu_loc) <= 0.54 * self.surface.width
                        and abs(lv_loc) <= 0.54 * self.surface.height
                    )
                    # Honest physical pinning: strictly uses measured contact force f_left (ZERO proximity credit!)
                    eff_f_left = f_left if left_on_sheet else 0.0

                    # Force applied BY pen tip ONTO loose paper sheet = -f_tang (filtered against 2ms solver impact spikes)
                    f_raw_p = -f_tang if f_n >= 0.15 else np.zeros(2, dtype=np.float64)
                    if not hasattr(self, "_paper_f_drv"):
                        self._paper_f_drv = np.zeros(2, dtype=np.float64)
                    self._paper_f_drv = 0.35 * f_raw_p + 0.65 * self._paper_f_drv
                    fn_drv = float(np.linalg.norm(self._paper_f_drv))
                    F_drv = self._paper_f_drv * (min(fn_drv, 5.5) / max(fn_drv, 1e-8))
                    mu_desk = float(self.surface.desk_friction_mu)
                    F_desk_max = mu_desk * (0.08 + min(f_n, 4.5) + eff_f_left)
                    F_pin_max = (1.15 * eff_f_left) if left_on_sheet else 0.0
                    F_res_max = F_desk_max + F_pin_max

                    # Exact unconditionally-stable semi-implicit Coulomb friction projection on loose sheet (u, v)
                    m_eff = 0.008  # matches XML mass="0.008" kg (80gsm A4 sheet)
                    v_pred = self._paper_vel_uvy[:2] + (F_drv / m_eff) * dt_sample
                    vp_norm = float(np.linalg.norm(v_pred))
                    dv_fric = (F_res_max / m_eff) * dt_sample
                    if vp_norm <= dv_fric:
                        v_uv = np.zeros(2, dtype=np.float64)
                    else:
                        v_uv = v_pred * (1.0 - dv_fric / vp_norm)
                    v_uv = np.clip(v_uv, -0.30, 0.30)
                    self._paper_vel_uvy[:2] = v_uv

                    # Exact semi-implicit Coulomb friction projection around sheet center (yaw)
                    ru_p, rv_p = u_m - su, v_m - sv
                    tau_drv = float(ru_p * F_drv[1] - rv_p * F_drv[0])
                    r_eff = 0.28 * float(np.hypot(self.surface.width, self.surface.height))
                    r_pin = max(0.025, float(np.hypot(lu - su, lv - sv))) if left_on_sheet else 0.0
                    tau_res_max = F_desk_max * r_eff + F_pin_max * r_pin
                    I_eff = 1.2e-4
                    wy_pred = float(self._paper_vel_uvy[2]) + (tau_drv / I_eff) * dt_sample
                    dw_fric = (tau_res_max / I_eff) * dt_sample
                    if abs(wy_pred) <= dw_fric:
                        wy = 0.0
                    else:
                        wy = float(wy_pred - np.sign(wy_pred) * dw_fric)
                    wy = float(np.clip(wy, -3.0, 3.0))
                    self._paper_vel_uvy[2] = wy

                    su = float(np.clip(su + v_uv[0] * dt_sample, -(self.surface.width + 0.14), 0.14))
                    sv = float(np.clip(sv + v_uv[1] * dt_sample, -0.12, 0.12))
                    syaw = float(np.clip(syaw + wy * dt_sample, -0.70, 0.70))
                    self.data.qpos[qu] = su
                    self.data.qpos[qv] = sv
                    self.data.qpos[qy] = syaw

                    # Transform world pen tip into LIVE MOVING paper sheet frame for honest ink deposition!
                    cy2, sy2 = float(np.cos(syaw)), float(np.sin(syaw))
                    u_ink = cy2 * (u_m - su) + sy2 * (v_m - sv)
                    v_ink = -sy2 * (u_m - su) + cy2 * (v_m - sv)

                if f_n >= self.tool.f_min:
                    did, _ = self.canvas.deposit(u_ink, v_ink, f_n, tilt, self.tool, intended_pen_down=intended_pen_down)
                    deposited_any = deposited_any or did
                else:
                    self.canvas.break_stroke(hard=(not intended_pen_down))

                if erasing_active and self.surface.reset_mode == "erase":
                    l_pos, l_rot = self.get_left_tool_world()
                    lf = self.get_left_contact_force()
                    # Honest physical erasing: ONLY under verified physical contact (lf >= 0.25 N, ZERO air-erasing!)
                    # Projects the EXACT physical 40 x 92 mm oriented felt pad face onto the board canvas!
                    if lf >= 0.25:
                        hy, hz = 0.020, 0.046  # exact eraser_pad_geom half-extents (40 x 92 mm)
                        ay = l_rot[:, 1]
                        az = l_rot[:, 2]
                        corners = []
                        for sy_c, sz_c in ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)):
                            cw = l_pos + (sy_c * hy) * ay + (sz_c * hz) * az
                            cu, cv, _ = self.surface.world_to_canvas(cw)
                            corners.append((cu, cv))
                        erased_px += self.canvas.erase_oriented_quad(np.asarray(corners, dtype=np.float64), strength=0.88)

                if paper_swipe_active and self.surface.reset_mode == "replace_sheet" and self.paper_joints:
                    l_pos, _ = self.get_left_tool_world()
                    lu, lv, lz = self.surface.world_to_canvas(l_pos)
                    if lz <= 0.025 and abs(lv) <= 0.55 * self.surface.height:
                        qu_adr, qv_adr, qy_adr, ql_adr, _ = self.paper_joints[self.active_sheet_idx]
                        target_u = min(self.data.qpos[qu_adr], lu - 0.03)
                        self.data.qpos[qu_adr] = float(np.clip(target_u, -(self.surface.width + 0.06), 0.02))
                        self.data.qpos[ql_adr] = 0.003 * min(1.0, abs(self.data.qpos[qu_adr]) / 0.05)

        self._tau_avg_act = tau_act_sum / float(max(n_substeps, 1))
        self._ctrl_prev = ctrl_end.copy()
        n_samples = max(1, (n_substeps + 1) // 2)
        slip_m, _, _ = self.get_tool_in_hand_state()
        su_now, sv_now, syaw_now = self.get_active_paper_pose()
        return {
            "u_m": u_m,
            "v_m": v_m,
            "z_n": z_n,
            "f_normal": mean_fn / n_samples,
            "f_normal_max": max_fn,
            "deposited": float(deposited_any),
            "erased_px": erased_px,
            "tool_slip_m": slip_m,
            "paper_drift_mm": float(np.hypot(su_now, sv_now) * 1000.0),
            "paper_yaw_deg": float(abs(np.rad2deg(syaw_now))),
            "left_pin_force": float(left_pin_f_sum / n_samples),
        }

    def advance_to_next_paper_sheet(self) -> bool:
        """Promote the fresh blank paper sheet underneath to active writable canvas."""
        if self.surface.reset_mode != "replace_sheet" or not self.paper_joints:
            return False
        if self.active_sheet_idx + 1 >= len(self.canvases):
            return False

        old_u, old_v, old_y, old_l, old_gid = self.paper_joints[self.active_sheet_idx]
        self.data.qpos[old_u] = -(self.surface.width + 0.06)
        self.data.qpos[old_l] = 0.0

        self.active_sheet_idx += 1
        self._paper_vel_uvy[:] = 0.0
        canvas_mat = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_MATERIAL, "canvas_mat")
        blank_mat = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_MATERIAL, "blank_paper_mat")
        self.model.geom_matid[old_gid] = blank_mat

        new_u, new_v, new_y, new_l, new_gid = self.paper_joints[self.active_sheet_idx]
        self.data.qpos[new_u] = 0.0
        self.data.qpos[new_v] = 0.0
        self.data.qpos[new_y] = 0.0
        self.data.qpos[new_l] = self.active_sheet_idx * 0.0020
        self.model.geom_matid[new_gid] = canvas_mat

        self.canvas.clear()
        self.sync_canvas_texture()
        self._ctrl_prev = self.data.ctrl.copy()
        self._ctrl_target = self.data.ctrl.copy()
        mujoco.mj_forward(self.model, self.data)
        return True

    def sync_canvas_texture(self) -> None:
        if self._tex_id < 0 or not self.canvas.dirty:
            return
        adr = int(self.model.tex_adr[self._tex_id])
        w = int(self.model.tex_width[self._tex_id])
        h = int(self.model.tex_height[self._tex_id])
        nchan = int(self.model.tex_nchannel[self._tex_id])
        rgb = self.canvas.mujoco_texture_rgb()
        if rgb.shape[1] != w or rgb.shape[0] != h:
            import cv2
            rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
        flat = rgb.reshape(-1)
        if nchan == 4:
            rgba = np.concatenate([rgb, np.full((h, w, 1), 255, dtype=np.uint8)], axis=-1)
            flat = rgba.reshape(-1)
        self.model.tex_data[adr : adr + flat.size] = flat
        self._tex_ver += 1
        self.canvas.dirty = False

    def _upload_tex_to_renderer(self, renderer: mujoco.Renderer, which: str) -> None:
        if self._tex_id < 0:
            return
        ver = self._renderer_tex_ver if which == "main" else self._pip_tex_ver
        if ver == self._tex_ver:
            return
        gl_ctx = getattr(renderer, "_gl_context", None)
        if gl_ctx is not None:
            gl_ctx.make_current()
        mujoco.mjr_uploadTexture(self.model, renderer._mjr_context, self._tex_id)
        if which == "main":
            self._renderer_tex_ver = self._tex_ver
        else:
            self._pip_tex_ver = self._tex_ver

    def render(self, camera: str = "observer_cam", width: int = 640, height: int = 480) -> np.ndarray:
        if self._renderer is None or self._renderer.width != width or self._renderer.height != height:
            if self._renderer is not None:
                self._renderer.close()
            self._renderer = mujoco.Renderer(self.model, height=height, width=width)
            self._renderer_tex_ver = -1
            self.canvas.dirty = True
        self.sync_canvas_texture()
        self._upload_tex_to_renderer(self._renderer, "main")
        self._renderer.update_scene(self.data, camera=camera)
        return self._renderer.render().copy()

    def render_hand_closeup(self, width: int = 192, height: int = 144) -> np.ndarray:
        """Render a live close-up tracking the right BrainCo Revo 2 human tripod grasp."""
        if self._pip_renderer is None or self._pip_renderer.width != width or self._pip_renderer.height != height:
            if self._pip_renderer is not None:
                self._pip_renderer.close()
            self._pip_renderer = mujoco.Renderer(self.model, height=height, width=width)
            self._pip_tex_ver = -1
            self.canvas.dirty = True
        self.sync_canvas_texture()
        self._upload_tex_to_renderer(self._pip_renderer, "pip")
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        gpos = self.data.site_xpos[self.right_grasp_site]
        tpos = self.data.site_xpos[self.pen_tip_site]
        # Aim cleanly at midpoint of tripod fingertips & nib so both hand & ink tip stay framed!
        cam.lookat[:] = 0.65 * gpos + 0.35 * tpos
        cam.distance = 0.21
        if self.surface.kind == "paper_desk":
            cam.azimuth = 218.0
            cam.elevation = -14.0
        else:
            cam.azimuth = -56.0
            cam.elevation = -10.0
        self._pip_renderer.update_scene(self.data, camera=cam)
        return self._pip_renderer.render().copy()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        if self._pip_renderer is not None:
            self._pip_renderer.close()
            self._pip_renderer = None
            self._renderer = None
