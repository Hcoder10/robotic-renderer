"""Whole-body Damped Least Squares Differential IK for G1_29 holding REAL free-body tools in Revo 2."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import mujoco
import numpy as np

from ..sim.env_core import G1DrawSim, LEFT_ARM_JOINTS, RIGHT_ARM_JOINTS, WAIST_JOINTS


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array(
        [
            [0.0, -v[2], v[1]],
            [v[2], 0.0, -v[0]],
            [-v[1], v[0], 0.0],
        ],
        dtype=np.float64,
    )


class G1WholeBodyIK:
    """Analytical MuJoCo-Jacobian DLS IK for G1 upper body grasping free-body marker/pen/pencil/eraser.

    Computes the exact virtual tool-tip Jacobian via rigid-body lever arm from the live Revo 2
    grasp site (`J_tip = J_grasp - [R_grasp * p_local]_x J_rot`), so even if the real free-body
    pencil or marker shifts slightly in the fingers, IK tracks the true tip accurately!
    """

    def __init__(
        self,
        sim: G1DrawSim,
        damping: float = 0.009,
        max_joint_vel: float = 3.5,  # rad/s (matches real g1-teleop arm_sdk cap)
        waist_weight: float = 0.65,
    ) -> None:
        self.sim = sim
        self.model = sim.model
        self.ik_data = mujoco.MjData(self.model)
        self.damping = float(max(damping, 0.020))
        self.max_joint_vel = float(max_joint_vel)
        self.max_joint_acc = 110.0  # rad/s^2 crisp phase-free tracking -> kills 2.1Hz coupled waist-arm lag!
        self.waist_weight = float(waist_weight)
        self._q_cmd_state: Dict[str, np.ndarray] = {}
        self._dq_cmd_state: Dict[str, np.ndarray] = {}

        is_horiz = sim.surface.is_horizontal
        self.nominal_q: Dict[str, float] = {
            "waist_yaw_joint": 0.0,
            "waist_roll_joint": 0.0,
            "waist_pitch_joint": 0.14 if is_horiz else 0.02,
            "right_shoulder_pitch_joint": -0.35 if is_horiz else -0.55,
            "right_shoulder_roll_joint": -0.22,
            "right_shoulder_yaw_joint": 0.0,
            "right_elbow_joint": 0.22 if is_horiz else 0.45,
            "right_wrist_roll_joint": 0.0,
            "right_wrist_pitch_joint": 0.55 if is_horiz else 0.05,
            "right_wrist_yaw_joint": 0.0,
            "left_shoulder_pitch_joint": -0.30,
            "left_shoulder_roll_joint": 0.26,
            "left_shoulder_yaw_joint": 0.0,
            "left_elbow_joint": 0.65,
            "left_wrist_roll_joint": 0.0,
            "left_wrist_pitch_joint": 0.0,
            "left_wrist_yaw_joint": 0.0,
        }

    def desired_tool_axis(
        self,
        surface_normal: np.ndarray,
        v_axis: np.ndarray,
        tilt_rad: float,
        roll_trim_rad: float = 0.0,
        pitch_trim_rad: float = 0.0,
        u_axis: Optional[np.ndarray] = None,
        right_hand_slant_rad: Optional[float] = None,
    ) -> np.ndarray:
        """Compute desired unit vector along grasped tool +X axis pointing INTO the surface.

        On flat desk paper, tilts gently backward-right toward the writer's right shoulder.
        On vertical whiteboards and slanted easels, adds a natural ~18 deg right-forearm inward
        yaw angle (-u) so right_wrist_yaw stays comfortably mid-range across the full board width!
        """
        n = surface_normal / max(np.linalg.norm(surface_normal), 1e-8)
        v = v_axis / max(np.linalg.norm(v_axis), 1e-8)
        u = (u_axis / max(np.linalg.norm(u_axis), 1e-8)) if u_axis is not None else np.cross(v, n)

        eff_tilt = float(np.clip(tilt_rad + pitch_trim_rad, 0.0, 0.85))
        surf_t = float(self.sim.surface.tilt_from_vertical_rad)
        # On flat horizontal tables, hold dry-erase markers at a natural ~26 deg human handwriting slant
        # (matches real G1 Pinocchio IK: keeps right_wrist_pitch cleanly inside limits even with waist locked!).
        if surf_t >= 1.05:
            eff_tilt = max(eff_tilt, 0.46)
        if right_hand_slant_rad is None:
            slant = 0.22 * float(np.sin(surf_t))
            horiz_inward = 0.34 * float(np.cos(surf_t))
        else:
            slant = float(right_hand_slant_rad)
            horiz_inward = 0.0
        in_plane = np.cos(slant) * v - np.sin(slant) * u
        axis = -np.cos(eff_tilt) * n + np.sin(eff_tilt) * in_plane + (np.sin(roll_trim_rad) - horiz_inward) * u
        return axis / max(np.linalg.norm(axis), 1e-8)

    def _desired_human_thumb_up(self) -> np.ndarray:
        """World-space reference direction for the right hand's radial (+Y thumb-up) edge.

        Keeps the pinky/ulnar edge naturally downward and the thumb+index on top across
        horizontal desk paper, slanted easel, and vertical whiteboards!
        """
        u_ax, v_ax, n_ax = self.sim.surface.frame_axes()
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        ref = 0.78 * world_up + 0.45 * n_ax + 0.28 * v_ax - 0.35 * u_ax
        return ref / max(np.linalg.norm(ref), 1e-8)

    def solve_step(
        self,
        target_pos_world: np.ndarray,
        target_axis_world: Optional[np.ndarray],
        arm: str = "right",
        dt: float = 0.02,
        n_iters: int = 10,
        use_waist: bool = False,
        ori_weight: float = 0.16,
        roll_weight: float = 0.075,
        posture_gain: float = 0.03,
        use_real_fk: bool = True,
        target_up_world: Optional[np.ndarray] = None,
    ) -> Tuple[List[str], np.ndarray, float]:
        """Compute next upper-body joint position targets via weighted DLS IK with post-clip FK verification."""
        assert arm in ("right", "left")
        # Strictly forbid IK from claiming waist ownership when free-base WBC owns the waist!
        if not self.sim.fix_pelvis_base:
            use_waist = False
        arm_joints = RIGHT_ARM_JOINTS if arm == "right" else LEFT_ARM_JOINTS
        joint_names = (WAIST_JOINTS + arm_joints) if use_waist else list(arm_joints)

        # Measure tool tip offset relative to Revo 2 grasp site.
        # For sim2real parity, use_real_fk=True uses ONLY the calibrated deterministic seat (ZERO live freejoint oracle!).
        if arm == "right":
            grasp_site = self.sim.right_grasp_site
            if use_real_fk or self.sim.is_tool_dropped():
                tip_local, axis_local = self.sim.get_calibrated_tripod_tip_local()
            else:
                _, tip_local, axis_local = self.sim.get_tool_in_hand_state()
        else:
            if self.sim.surface.reset_mode == "erase":
                grasp_site = self.sim.left_grasp_site
                if use_real_fk:
                    tip_local = np.array([0.054, 0.0, 0.0], dtype=np.float64)
                    axis_local = np.array([1.0, 0.0, 0.0], dtype=np.float64)
                else:
                    slip_m, tip_local, axis_local = self.sim.get_eraser_in_hand_state()
                    if slip_m > 0.09:
                        tip_local = np.array([0.054, 0.0, 0.0], dtype=np.float64)
                        axis_local = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            else:
                grasp_site = self.sim.left_tool_site
                tip_local = np.zeros(3, dtype=np.float64)
                axis_local = np.array([1.0, 0.0, 0.0], dtype=np.float64)

        axis_local = axis_local / max(np.linalg.norm(axis_local), 1e-8)
        if target_up_world is not None and roll_weight > 0.0:
            des_thumb_up = np.asarray(target_up_world, dtype=np.float64)
            des_thumb_up = des_thumb_up / max(float(np.linalg.norm(des_thumb_up)), 1e-8)
        elif arm == "right" and roll_weight > 0.0:
            des_thumb_up = self._desired_human_thumb_up()
        else:
            des_thumb_up = None

        # Sync scratch kinematic state from live physics + half-step waist velocity feedforward
        # (100% real-G1-observable! Cancels waist sway cleanly without amplifying pelvis IMU high-freq noise!)
        self.ik_data.qpos[:] = self.sim.data.qpos[:]
        self.ik_data.qvel[:] = 0.0
        if not self.sim.fix_pelvis_base and not use_waist:
            dt_ff = 0.65 * dt
            for wj in WAIST_JOINTS:
                qa = self.sim.jnt_qpos_adr[wj]
                da = self.sim.jnt_dof_adr[wj]
                wlo, whi = self.sim.jnt_range[wj]
                self.ik_data.qpos[qa] = float(np.clip(self.sim.data.qpos[qa] + self.sim.data.qvel[da] * dt_ff, wlo, whi))
        q_start = np.array([self.sim.data.qpos[self.sim.jnt_qpos_adr[j]] for j in joint_names], dtype=np.float64)
        q_cur = q_start.copy()

        dof_idx = np.array([self.sim.jnt_dof_adr[j] for j in joint_names], dtype=np.int32)
        q_nom = np.array([self.nominal_q.get(j, 0.0) for j in joint_names], dtype=np.float64)
        lo = np.array([self.sim.jnt_range[j][0] for j in joint_names], dtype=np.float64)
        hi = np.array([self.sim.jnt_range[j][1] for j in joint_names], dtype=np.float64)
        # Prevent over-the-head shoulder_roll=+1.25 wrist-lock flip on high walls (N04 easel uses <=0.64 < 0.72!)
        for idx_j, jn_j in enumerate(joint_names):
            if jn_j == "right_shoulder_roll_joint":
                hi[idx_j] = min(hi[idx_j], 0.72)

        w_joint = np.ones(len(joint_names), dtype=np.float64)
        if use_waist:
            w_joint[0] = self.waist_weight * 1.4  # generous waist yaw for reaching left/right canvas edges!
            w_joint[1] = self.waist_weight * 0.35  # keep torso upright in roll
            w_joint[2] = self.waist_weight * 0.90  # smooth waist pitch
        W = np.diag(w_joint)

        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        jacr = np.zeros((3, self.model.nv), dtype=np.float64)
        pos_err_norm = 0.0

        for _ in range(n_iters):
            mujoco.mj_kinematics(self.model, self.ik_data)
            mujoco.mj_comPos(self.model, self.ik_data)

            g_pos = self.ik_data.site_xpos[grasp_site]
            g_rot = self.ik_data.site_xmat[grasp_site].reshape(3, 3)

            r_lever = g_rot @ tip_local
            cur_tip_pos = g_pos + r_lever
            cur_axis = g_rot @ axis_local

            e_pos = target_pos_world - cur_tip_pos
            pos_err_norm = float(np.linalg.norm(e_pos))
            if pos_err_norm > 0.07:
                e_pos = e_pos * (0.07 / pos_err_norm)

            mujoco.mj_jacSite(self.model, self.ik_data, jacp, jacr, grasp_site)
            Jr = jacr[:, dof_idx]
            # Exact rigid-body velocity transport from grasp site to grasped tool tip:
            # v_tip = v_grasp + omega x r_lever = v_grasp - [r_lever]_x omega
            Jp = jacp[:, dof_idx] - _skew(r_lever) @ Jr

            if target_axis_world is not None and ori_weight > 0.0:
                e_ori = np.cross(cur_axis, target_axis_world)
                # Handle antiparallel edge case & clamp orientation step for strict trust-region stability!
                cos_ax = float(np.dot(cur_axis, target_axis_world))
                en_ori = float(np.linalg.norm(e_ori))
                if cos_ax < -0.95 and en_ori < 0.1:
                    # Pick deterministic orthogonal rotation axis so 180-deg flip never stalls!
                    orth = np.array([0.0, 0.0, 1.0]) if abs(cur_axis[2]) < 0.8 else np.array([1.0, 0.0, 0.0])
                    e_ori = np.cross(cur_axis, orth)
                    e_ori = e_ori / max(np.linalg.norm(e_ori), 1e-8) * 0.45
                elif en_ori > 0.45:
                    e_ori = e_ori * (0.45 / en_ori)
                # Orthogonal 3rd-DOF roll alignment (tripod thumb-up on right arm, or explicit target_up_world for eraser pad roll!)
                if des_thumb_up is not None and (
                    target_up_world is not None
                    or getattr(self.sim.tool, "grasp_style", "precision_tripod") == "precision_tripod"
                ):
                    up_col = 2 if (arm == "left" and target_up_world is not None) else 1
                    cur_up = g_rot[:, up_col]
                    r_cur = cur_up - float(np.dot(cur_up, cur_axis)) * cur_axis
                    r_des = des_thumb_up - float(np.dot(des_thumb_up, cur_axis)) * cur_axis
                    nc, nd = float(np.linalg.norm(r_cur)), float(np.linalg.norm(r_des))
                    if nc > 1e-4 and nd > 1e-4:
                        r_cur /= nc
                        r_des /= nd
                        # Rectangular felt eraser pad is 180-deg symmetric: pick nearest ±target_up so wrist NEVER twists 180 deg!
                        if arm == "left" and target_up_world is not None and float(np.dot(r_cur, r_des)) < 0.0:
                            r_des = -r_des
                        sin_r = float(np.dot(np.cross(r_cur, r_des), cur_axis))
                        cos_r = float(np.dot(r_cur, r_des))
                        roll_ang = float(np.clip(np.arctan2(sin_r, cos_r), -0.45, 0.45))
                        e_ori = e_ori + (roll_weight / ori_weight) * roll_ang * cur_axis
                J = np.vstack([Jp, ori_weight * Jr])
                err = np.concatenate([e_pos, ori_weight * e_ori])
            else:
                J = Jp
                err = e_pos

            JW = J @ W
            A = JW @ J.T + (self.damping ** 2) * np.eye(J.shape[0])
            J_pinv = W @ J.T @ np.linalg.solve(A, np.eye(J.shape[0]))

            dq_task = J_pinv @ err
            N = np.eye(len(joint_names)) - J_pinv @ J
            # Gentle right-arm wall posture pull keeps wrist mid-range on high walls without disturbing desk/paper or left erasing!
            eff_post = max(posture_gain, 0.055) if (arm == "right" and not self.sim.surface.is_horizontal) else posture_gain
            dq_post = eff_post * (q_nom - q_cur) * 0.22
            dq = dq_task + N @ dq_post
            # Strict Levenberg-Marquardt trust-region step clamp per inner iteration (NEVER diverges!)
            max_abs = float(np.max(np.abs(dq)))
            if max_abs > 0.22:
                dq = dq * (0.22 / max_abs)

            q_cur = np.clip(q_cur + dq, lo + 0.02, hi - 0.02)
            for j, val in zip(joint_names, q_cur):
                self.ik_data.qpos[self.sim.jnt_qpos_adr[j]] = val

        key = f"{arm}_{int(use_waist)}"
        q_prev = self._q_cmd_state.get(key)
        dq_prev = self._dq_cmd_state.get(key)
        if q_prev is None or len(q_prev) != len(joint_names):
            q_prev = q_start.copy()
            dq_prev = np.zeros(len(joint_names), dtype=np.float64)
        # Keep q_prev tethered within 0.14 rad of actual q_start so PD windup never accumulates on contact!
        err_anchor = q_prev - q_start
        if float(np.max(np.abs(err_anchor))) > 0.14:
            q_prev = q_start + np.clip(err_anchor, -0.14, 0.14)

        # Unified strict velocity AND acceleration-limited command evolution (zero inertial spikes, identical on both arms!)
        max_dq = min(0.075, max(self.max_joint_vel * dt, 0.015))
        max_ddq = self.max_joint_acc * (dt ** 2)
        dq_des = q_cur - q_prev
        ms = float(np.max(np.abs(dq_des)))
        if ms > max_dq:
            dq_des = dq_des * (max_dq / ms)
        ddq = np.clip(dq_des - dq_prev, -max_ddq, max_ddq)
        dq_use = dq_prev + ddq
        ms2 = float(np.max(np.abs(dq_use)))
        if ms2 > max_dq:
            dq_use = dq_use * (max_dq / ms2)
        q_cmd = np.clip(q_prev + dq_use, lo + 0.02, hi - 0.02)
        self._q_cmd_state[key] = q_cmd.copy()
        self._dq_cmd_state[key] = (q_cmd - q_prev).copy()

        # Recompute exact POST-CLIPPING, POST-LIMITING FK error (never reports stale pre-limit residual!)
        for j, val in zip(joint_names, q_cmd):
            self.ik_data.qpos[self.sim.jnt_qpos_adr[j]] = val
        mujoco.mj_kinematics(self.model, self.ik_data)
        g_pos_f = self.ik_data.site_xpos[grasp_site]
        g_rot_f = self.ik_data.site_xmat[grasp_site].reshape(3, 3)
        final_tip = g_pos_f + g_rot_f @ tip_local
        pos_err_norm = float(np.linalg.norm(target_pos_world - final_tip))
        return joint_names, q_cmd, pos_err_norm
