#!/usr/bin/env python3
"""Gantry-Free 29-DOF Whole-Body Crouch/Bend + Bimanual Manipulation Balance RL Trainer (Burn The Chat v4).

Warm-starts directly from our real-G1-proven `checkpoints/gold_real_g1_blind_10hz_20261215/model_final.pt`
(`obs_dim=210, act_dim=29, history=8, obs_version=6, LoopedMoEController`) so the trained policy is a 100%
drop-in for `g1_gameborn_loco_deploy.py` and the ARM64 C-kernel (`libfast_looped_moe.so`, ~9 ms on Orin NX).

Capabilities trained across 2048 parallel GPU MuJoCo-Warp worlds with full 14-tensor Real-G1 Sim2Real DR:
  1. True Gantry-Free 29-DOF Balance: zero welded pelvis, exact real contact physics (elliptic cone, impratio=5).
  2. Deep Athletic Knee-Squat + Forward Bend: smoothly tracks commanded pelvis height `z_cmd in [0.46, 0.78] m`
     (32 cm vertical range: low coffee table -> eye-level wall whiteboard!) and `torso_pitch_cmd in [-0.08, +0.40] rad`.
  3. Knee-First Waist-Thermal Protection (direct lesson from real G1 v12 tests where waist_roll hit 71 C):
     rewards knee/hip squat lowering and directly penalizes waist_roll/pitch differential torque > 11 Nm.
  4. Zero-Interference Bimanual Arm Pass-Through: when `stance_lock=1` (drawing / pinning / erasing / pickup),
     the 14 arm joints track `q_upper_ref[3:17]` directly while 12-DOF legs + 3-DOF waist cancel all reaction
     wrenches (+/-16 N at both hands!) with statue-still torso stability and zero foot drift.
  5. Omni Walking & Smooth Approach (`stance_lock=0`): walks forward/back/strafe/turn while carrying marker & eraser.

Exact zero-privileged-info `slot[0:91]` contract (obs[97:188], identity-normalized mean=0, var=1):
  slot[0]     : (pelvis_z_cmd - 0.72) / 0.26      in [-1.0, +0.23]
  slot[1]     : torso_pitch_cmd / 0.40            in [-0.20, +1.05]
  slot[2]     : stance_lock                       (0.0 = walk/approach, 1.0 = draw/manipulate in place)
  slot[3:20]  : (q_upper_ref - default_q[12:29])  17-DOF commanded waist(3) + L_arm(7) + R_arm(7)
  slot[20:26] : ext_hand_force_hint_body / 15.0   [fR_x, fR_y, fR_z, fL_x, fL_y, fL_z] (zeroed 35% of envs!)
  slot[26:91] : 0.0
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import torch.nn as nn
import warp as wp

from gameborn.env import FOOT_SCAN_DIM, OBS_VERSION, actor_obs, body_state, obs_dims, stand_height
from gameborn.mc.items import revo2_hands
from gameborn.models import ActorCritic
from gameborn.revo2 import REAL_CONTACT_PHYSICS
from gameborn.runner import actor_kwargs
from gameborn.spec import FOOT_SITES, build
from gameborn.wbc import NB

wp.config.quiet = True

TAU_LIMITS = np.array([
    88.0, 139.0, 88.0, 139.0, 50.0, 50.0,      # left leg
    88.0, 139.0, 88.0, 139.0, 50.0, 50.0,      # right leg
    88.0,  50.0, 50.0,                         # waist
    25.0,  25.0, 25.0,  25.0, 25.0,  5.0, 5.0, # left arm
    25.0,  25.0, 25.0,  25.0, 25.0,  5.0, 5.0, # right arm
], dtype=np.float32)

# Exact hybrid real-G1 arm gains (Unitree SDK / HoST RSS 2025) paired with IRL-proven mjlab10hz_w50 legs+waist
ARM_KP_DRAW = np.array([
    50.0, 50.0, 50.0, 50.0, 40.0, 20.0, 20.0,  # left arm
    50.0, 50.0, 50.0, 50.0, 40.0, 20.0, 20.0,  # right arm
], dtype=np.float32)
ARM_KD_DRAW = np.array([
    1.5, 1.5, 1.5, 1.5, 1.5, 1.0, 1.0,
    1.5, 1.5, 1.5, 1.5, 1.5, 1.0, 1.0,
], dtype=np.float32)

ANKLE_IDX = [4, 5, 10, 11]
KNEE_IDX = [3, 9]
HIP_P_IDX = [0, 6]
ANK_P_IDX = [4, 10]
WAIST_RP_IDX = [13, 14]
LEG_IDX = list(range(12))
ARM_IDX = list(range(15, 29))


def _quat_pitch_roll(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Yaw-invariant body-frame torso pitch (+ = leaning forward) and roll from wxyz quaternion."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    # World +Z expressed in body frame: R^T @ [0, 0, 1]
    uz_x = 2.0 * (x * z - w * y)
    uz_y = 2.0 * (y * z + w * x)
    uz_z = (1.0 - 2.0 * (x * x + y * y)).clamp(min=1e-4)
    pitch = torch.atan2(-uz_x, uz_z)  # +pitch = torso leans forward toward +X
    roll = torch.atan2(uz_y, uz_z)    # +roll = torso leans right toward -Y
    return pitch, roll


class RealG1DrawWBCEnv:
    """2048-world GPU MuJoCo-Warp environment for gantry-free squatting/bending bimanual drawing balance."""

    def __init__(
        self,
        n: int = 2048,
        device: str = "cuda:0",
        seed: int = 20261220,
        jcap: float = 0.55,
        rcap: float = 0.22,
        waist_rp_kp: float = 50.0,
        waist_rp_kd: float = 3.0,
    ):
        self.n = n
        self.dev_str = device
        self.dev = torch.device(device)
        self.dt = 0.02
        self.history = 8
        self.jcap = float(jcap)
        self.rcap = float(rcap)
        self.gen = torch.Generator(device=self.dev).manual_seed(seed)
        self.dr_scale = 0.30

        def _add_real_floor(spec: mujoco.MjSpec):
            for eq in list(spec.equalities):
                spec.delete(eq)
            b = spec.worldbody.add_body(name="real_floor", mocap=True, pos=[0.0, 0.0, -1.0])
            b.add_geom(
                name="real_floor_g",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[60.0, 60.0, 1.0],
                condim=3,
                friction=[0.95, 0.005, 0.0001],
                priority=2,
            )

        self.robot = build(
            "g1",
            physics=REAL_CONTACT_PHYSICS,
            floor=False,
            add=(revo2_hands(articulated=False), _add_real_floor),
            real_g1_pd=False,  # starts from mjlab10hz legs+waist
        )
        mjm = self.robot.model
        assert mjm.neq == 0, f"STRICT REAL-CONTACT VIOLATION: neq={mjm.neq}"

        # Apply exact IRL-proven hybrid PD directly onto MjModel:
        #   - legs [0:12]    : mjlab10hz (40.2, 99.1, 28.5)
        #   - waist [12]     : mjlab10hz (40.2)
        #   - waist [13:15]  : w50 (50.0 / 3.0)
        #   - arms [15:29]   : real Unitree SDK precision arm gains (50/40/20)
        kp_arr = np.array(self.robot.kp[:NB], dtype=np.float32)
        kd_arr = np.array(self.robot.kd[:NB], dtype=np.float32)
        sc_arr = np.array(self.robot.action_scale[:NB], dtype=np.float32)

        kp_arr[13:15] = waist_rp_kp
        kd_arr[13:15] = waist_rp_kd
        sc_arr[13:15] = 0.25 * 50.0 / waist_rp_kp

        kp_arr[15:29] = ARM_KP_DRAW
        kd_arr[15:29] = ARM_KD_DRAW
        sc_arr[15:29] = 0.25 * TAU_LIMITS[15:29] / ARM_KP_DRAW

        for j in range(NB):
            mjm.actuator_gainprm[j, 0] = float(kp_arr[j])
            mjm.actuator_biasprm[j, 1] = -float(kp_arr[j])
            mjm.actuator_biasprm[j, 2] = -float(kd_arr[j])

        self.deploy_kp = kp_arr
        self.deploy_kd = kd_arr
        self.deploy_action_scale = sc_arr

        mjd = mujoco.MjData(mjm)
        mjd.qpos[:] = self.robot.init_qpos
        mjd.ctrl[:NB] = self.robot.default_q[:NB]
        mujoco.mj_forward(mjm, mjd)

        self.stand = stand_height(self.robot)
        bnames = [mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(mjm.nbody)]
        gnames = [mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_GEOM, i) for i in range(mjm.ngeom)]
        self.pelvis_bid = bnames.index("pelvis")
        self.torso_bid = bnames.index("torso_link")
        self.lwrist_bid = bnames.index("left_wrist_yaw_link")
        self.rwrist_bid = bnames.index("right_wrist_yaw_link")
        self.floor_gid = gnames.index("real_floor_g")
        self.floor_mocap_id = int(mjm.body_mocapid[bnames.index("real_floor")])
        self.feet = torch.tensor(
            [mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_SITE, s) for s in FOOT_SITES],
            dtype=torch.long,
            device=self.dev,
        )
        self.site_z0 = float(0.5 * (mjd.site_xpos[int(self.feet[0].item()), 2] + mjd.site_xpos[int(self.feet[1].item()), 2]))
        self.base_total_mass = float(mjm.body_subtreemass[self.pelvis_bid])
        is_rob_body = [(i > 0 and mjm.body_mocapid[i] < 0) for i in range(mjm.nbody)]
        self.rob_body_mask = torch.tensor(is_rob_body, dtype=torch.bool, device=self.dev)
        print(
            f"[DRAW-WBC] stand={self.stand:.3f}m mass={self.base_total_mass:.2f}kg "
            f"knee_kp={kp_arr[3]:.1f} waist_rp={kp_arr[14]:.1f}/{kd_arr[14]:.2f} arm_kp={kp_arr[22]:.1f}",
            flush=True,
        )

        batch_fields = (
            "geom_friction",
            "geom_solref",
            "actuator_gainprm",
            "actuator_biasprm",
            "actuator_forcerange",
            "body_mass",
            "body_inertia",
            "body_ipos",
            "body_subtreemass",
            "body_invweight0",
            "dof_damping",
            "dof_frictionloss",
            "dof_armature",
            "dof_invweight0",
        )
        with wp.ScopedDevice(device):
            self.m = mjw.put_model(mjm, batch_sizes={k: n for k in batch_fields})
            self.d = mjw.put_data(mjm, mjd, nworld=n, nconmax=128, njmax=512)

        self.qpos = wp.to_torch(self.d.qpos)
        self.qvel = wp.to_torch(self.d.qvel)
        self.ctrl = wp.to_torch(self.d.ctrl)
        self.act_force = wp.to_torch(self.d.actuator_force)
        self.xfrc = wp.to_torch(self.d.xfrc_applied)
        self.xquat = wp.to_torch(self.d.xquat)
        self.site_xpos = wp.to_torch(self.d.site_xpos)
        self.mocap_pos = wp.to_torch(self.d.mocap_pos)
        self.mocap_quat = wp.to_torch(self.d.mocap_quat)

        self.geom_friction = wp.to_torch(self.m.geom_friction)
        self.geom_solref = wp.to_torch(self.m.geom_solref)
        self.gain = wp.to_torch(self.m.actuator_gainprm)
        self.bias = wp.to_torch(self.m.actuator_biasprm)
        self.forcerange = wp.to_torch(self.m.actuator_forcerange)
        self.body_mass = wp.to_torch(self.m.body_mass)
        self.body_inertia = wp.to_torch(self.m.body_inertia)
        self.body_ipos = wp.to_torch(self.m.body_ipos)
        self.body_subtreemass = wp.to_torch(self.m.body_subtreemass)
        self.body_invweight0 = wp.to_torch(self.m.body_invweight0)
        self.dof_damping = wp.to_torch(self.m.dof_damping)
        self.dof_frictionloss = wp.to_torch(self.m.dof_frictionloss)
        self.dof_armature = wp.to_torch(self.m.dof_armature)
        self.dof_invweight0 = wp.to_torch(self.m.dof_invweight0)

        self.geom_friction0 = self.geom_friction[0].clone()
        self.geom_solref0 = self.geom_solref[0].clone()
        self.gain0 = self.gain[0].clone()
        self.bias0 = self.bias[0].clone()
        self.forcerange0 = self.forcerange[0].clone()
        self.body_mass0 = self.body_mass[0].clone()
        self.body_inertia0 = self.body_inertia[0].clone()
        self.body_ipos0 = self.body_ipos[0].clone()
        self.body_subtreemass0 = self.body_subtreemass[0].clone()
        self.body_invweight0_0 = self.body_invweight0[0].clone()
        self.dof_damping0 = self.dof_damping[0].clone()
        self.dof_frictionloss0 = self.dof_frictionloss[0].clone()
        self.dof_armature0 = self.dof_armature[0].clone()
        self.dof_invweight0_0 = self.dof_invweight0[0].clone()

        self.init_qpos0 = torch.tensor(self.robot.init_qpos, dtype=torch.float32, device=self.dev)
        self.default_q = torch.tensor(self.robot.default_q[:NB], dtype=torch.float32, device=self.dev)
        self.scale = torch.tensor(sc_arr, dtype=torch.float32, device=self.dev)
        self.lo = torch.tensor(self.robot.target_lo[:NB], dtype=torch.float32, device=self.dev)
        self.hi = torch.tensor(self.robot.target_hi[:NB], dtype=torch.float32, device=self.dev)
        self.qadr = torch.tensor(self.robot.qadr[:NB], dtype=torch.long, device=self.dev)
        self.vadr = torch.tensor(self.robot.vadr[:NB], dtype=torch.long, device=self.dev)
        self.tau_lim = torch.tensor(TAU_LIMITS, dtype=torch.float32, device=self.dev)
        self.ankle_idx = torch.tensor(ANKLE_IDX, dtype=torch.long, device=self.dev)
        self.arm_idx = torch.tensor(ARM_IDX, dtype=torch.long, device=self.dev)

        # Full waist balance authority (1.0 * scale[12:15] around upright preload) so torso NEVER sags when arms extend!
        self.waist_res_scale = 1.00 * self.scale[12:15]
        self.arm_walk_res_scale = 0.20 * self.scale[15:29]

        base_obs_dim, _ = obs_dims(NB)
        self.obs_dim = base_obs_dim + FOOT_SCAN_DIM  # 210
        self.priv_dim = self.obs_dim + 10  # 220 (exact match to warm-start critic!)

        with wp.ScopedDevice(device):
            mjw.step(self.m, self.d)
            with wp.ScopedCapture() as cap:
                for _ in range(self.robot.physics.decimation):
                    mjw.step(self.m, self.d)
            self._graph = cap.graph

        # Regime assignment:
        #   0 (35%): Deep squat / bend + active bimanual drawing/pinning/erasing + contact wrenches (stance_lock=1)
        #   1 (25%): Precision standing / mid-squat ultra-steady drawing (stance_lock=1)
        #   2 (25%): Omni walking & positioning while carrying marker/eraser -> stop transitions (stance_lock=0 -> 1)
        #   3 (15%): Heavy wrench & shove recovery during squat/bend (stance_lock=1)
        self.regime = torch.zeros(n, dtype=torch.long, device=self.dev)
        c0 = int(0.35 * n)
        c1 = int(0.60 * n)
        c2 = int(0.85 * n)
        self.regime[c0:c1] = 1
        self.regime[c1:c2] = 2
        self.regime[c2:] = 3

        # Smooth curriculum on squat depth (0.64 -> 0.46 m) and hand wrenches (0 -> full 16 N)
        self.squat_curric = 0.15
        self.wrench_curric = 0.0

        self.ep_steps = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.max_ep = 550  # 11 seconds per episode
        self.next_cmd_step = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.next_push_step = torch.zeros(n, dtype=torch.long, device=self.dev)

        # Whole-body task commands
        self.cmd_vx = torch.zeros(n, device=self.dev)
        self.cmd_vy = torch.zeros(n, device=self.dev)
        self.cmd_wz = torch.zeros(n, device=self.dev)
        self.stance_lock = torch.ones(n, device=self.dev)
        self.pelvis_z_cmd = torch.full((n,), self.stand, device=self.dev)
        self.pelvis_z_tgt = torch.full((n,), self.stand, device=self.dev)
        self.torso_pitch_cmd = torch.zeros(n, device=self.dev)
        self.torso_pitch_tgt = torch.zeros(n, device=self.dev)

        # Smooth animated 17-DOF upper-body commands (waist[3] + L_arm[7] + R_arm[7])
        self.q_upper_ref = self.default_q[12:29][None, :].repeat(n, 1)
        self.q_upper_base = self.default_q[12:29][None, :].repeat(n, 1)
        self.q_upper_amp = torch.zeros(n, 17, device=self.dev)
        self.q_upper_freq = torch.ones(n, 17, device=self.dev)
        self.q_upper_phase = torch.zeros(n, 17, device=self.dev)

        # Bimanual external contact wrenches (body-frame force hints & world-frame forces on L/R wrists)
        self.f_hand_r_b = torch.zeros(n, 3, device=self.dev)
        self.f_hand_l_b = torch.zeros(n, 3, device=self.dev)
        self.f_hand_r_tgt = torch.zeros(n, 3, device=self.dev)
        self.f_hand_l_tgt = torch.zeros(n, 3, device=self.dev)
        self.hide_force_hint = torch.zeros(n, dtype=torch.bool, device=self.dev)

        self.anchor_xy = torch.zeros(n, 2, device=self.dev)
        self.anchor_yaw = torch.zeros(n, device=self.dev)
        self.pushed_grace = torch.zeros(n, dtype=torch.long, device=self.dev)

        # Action / latency / velocity buffers
        self.last_act = torch.zeros(n, NB, device=self.dev)
        self.prev_act = torch.zeros(n, NB, device=self.dev)
        self.f_body = torch.zeros(n, NB, device=self.dev)
        self.prev_f_body = torch.zeros(n, NB, device=self.dev)
        self.prev_dq = torch.zeros(n, NB, device=self.dev)
        self.delay_ticks = torch.ones(n, dtype=torch.long, device=self.dev)
        self.tgt_hist = self.default_q[None, None, :].repeat(n, 4, 1)
        self.hist = torch.zeros(n, self.history, self.obs_dim, device=self.dev)

        self.prev_foot_pos = torch.zeros(n, 2, 3, device=self.dev)
        self.foot_air_time = torch.zeros(n, 2, device=self.dev)
        self.was_foot_down = torch.ones(n, 2, dtype=torch.bool, device=self.dev)
        self.floor_norm = torch.tensor([[0.0, 0.0, 1.0]], device=self.dev).repeat(n, 1)
        self.is_rug = torch.zeros(n, dtype=torch.bool, device=self.dev)

        self.grav_bias = torch.zeros(n, 3, device=self.dev)
        self.gyro_bias = torch.zeros(n, 3, device=self.dev)
        self.q_bias = torch.zeros(n, NB, device=self.dev)
        self.use_dq_lag = torch.zeros(n, dtype=torch.bool, device=self.dev)

        # Metrics
        self.m_squat_fell: list[float] = []
        self.m_squat_zerr: list[float] = []
        self.m_squat_perr: list[float] = []
        self.m_squat_wtau: list[float] = []
        self.m_draw_fell: list[float] = []
        self.m_draw_sway: list[float] = []
        self.m_draw_drift: list[float] = []
        self.m_walk_fell: list[float] = []
        self.m_walk_verr: list[float] = []
        self.m_shove_fell: list[float] = []
        self.m_tau_peak: list[float] = []
        self.m_ank_peak: list[float] = []
        self.ep_max_tau = torch.zeros(n, device=self.dev)
        self.ep_max_ank = torch.zeros(n, device=self.dev)
        self.ep_max_wtau = torch.zeros(n, device=self.dev)
        self.ep_max_drift = torch.zeros(n, device=self.dev)

    def _ground_z(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        nx = self.floor_norm[:, 0:1]
        ny = self.floor_norm[:, 1:2]
        nz = self.floor_norm[:, 2:3].clamp(min=0.5)
        return -(nx * x + ny * y) / nz

    def _sample_task_commands(self, ids: torch.Tensor, is_reset: bool = False) -> None:
        k = len(ids)
        if k == 0:
            return
        reg = self.regime[ids]

        vx = torch.zeros(k, device=self.dev)
        vy = torch.zeros(k, device=self.dev)
        wz = torch.zeros(k, device=self.dev)
        slock = torch.ones(k, device=self.dev)
        z_tgt = torch.full((k,), self.stand, device=self.dev)
        p_tgt = torch.zeros(k, device=self.dev)

        # Regime 0: Deep squat + bend bimanual manipulation (pelvis_z curriculum 0.64 -> 0.46 m!)
        z_floor = 0.64 - 0.18 * float(self.squat_curric)  # 0.64 m -> 0.46 m
        m0 = reg == 0
        if bool(m0.any()):
            z0 = z_floor + (0.78 - z_floor) * torch.rand(k, device=self.dev, generator=self.gen)
            # Bias 42% toward deep squat (< z_floor + 0.14 m) so low coffee-table bending gets rich experience!
            deep = torch.rand(k, device=self.dev, generator=self.gen) < 0.42
            z0 = torch.where(deep, z_floor + 0.14 * torch.rand(k, device=self.dev, generator=self.gen), z0)
            p_max = 0.22 + 0.20 * float(self.squat_curric)
            p0 = -0.05 + (p_max + 0.05) * torch.rand(k, device=self.dev, generator=self.gen)
            z_tgt = torch.where(m0, z0, z_tgt)
            p_tgt = torch.where(m0, p0, p_tgt)

        # Regime 1: Precision standing / mid-squat drawing (pelvis_z in [0.60, 0.78] m, pitch in [-0.04, +0.24])
        m1 = reg == 1
        if bool(m1.any()):
            z1 = 0.60 + 0.18 * torch.rand(k, device=self.dev, generator=self.gen)
            p1 = -0.04 + 0.28 * torch.rand(k, device=self.dev, generator=self.gen)
            z_tgt = torch.where(m1, z1, z_tgt)
            p_tgt = torch.where(m1, p1, p_tgt)

        # Regime 2: Omni walking & approaching board (75% moving stance_lock=0, 25% smooth stop stance_lock=1)
        m2 = reg == 2
        if bool(m2.any()):
            u = torch.rand(k, device=self.dev, generator=self.gen)
            stop2 = u < 0.25
            vx2 = torch.where(stop2, torch.zeros(k, device=self.dev), (torch.rand(k, device=self.dev, generator=self.gen) - 0.35) * 0.75)
            vy2 = torch.where(stop2, torch.zeros(k, device=self.dev), (torch.rand(k, device=self.dev, generator=self.gen) - 0.50) * 0.46)
            wz2 = torch.where(stop2, torch.zeros(k, device=self.dev), (torch.rand(k, device=self.dev, generator=self.gen) - 0.50) * 1.10)
            # Allow slightly crouched walking too (0.64..0.76 m)
            z2 = 0.66 + 0.10 * torch.rand(k, device=self.dev, generator=self.gen)
            p2 = torch.where(stop2, 0.15 * torch.rand(k, device=self.dev, generator=self.gen), torch.zeros(k, device=self.dev))
            vx = torch.where(m2, vx2, vx)
            vy = torch.where(m2, vy2, vy)
            wz = torch.where(m2, wz2, wz)
            slock = torch.where(m2, stop2.float(), slock)
            z_tgt = torch.where(m2, z2, z_tgt)
            p_tgt = torch.where(m2, p2, p_tgt)

        # Regime 3: Heavy wrench + shove recovery across full squat range
        m3 = reg == 3
        if bool(m3.any()):
            z3 = (z_floor + 0.02) + (0.76 - (z_floor + 0.02)) * torch.rand(k, device=self.dev, generator=self.gen)
            p3 = (0.18 + 0.16 * float(self.squat_curric)) * torch.rand(k, device=self.dev, generator=self.gen)
            z_tgt = torch.where(m3, z3, z_tgt)
            p_tgt = torch.where(m3, p3, p_tgt)

        self.cmd_vx[ids] = vx
        self.cmd_vy[ids] = vy
        self.cmd_wz[ids] = wz
        self.stance_lock[ids] = slock
        self.pelvis_z_tgt[ids] = z_tgt
        self.torso_pitch_tgt[ids] = p_tgt
        if is_reset:
            # Start near stand height on reset and smoothly ramp into commanded squat!
            self.pelvis_z_cmd[ids] = torch.full((k,), self.stand, device=self.dev)
            self.torso_pitch_cmd[ids] = torch.zeros(k, device=self.dev)

        # Sample realistic bimanual upper-body base pose + smooth drawing/erasing oscillation
        q_base = self.default_q[12:29][None, :].repeat(k, 1)
        # Waist yaw [-0.38, +0.38], tiny roll [-0.06, +0.06], modest waist pitch assist [0..0.18] (legs do the main squat!)
        q_base[:, 0] = (torch.rand(k, device=self.dev, generator=self.gen) - 0.5) * 0.76 * slock
        q_base[:, 1] = (torch.rand(k, device=self.dev, generator=self.gen) - 0.5) * 0.12 * slock
        q_base[:, 2] = (p_tgt * 0.35).clamp(-0.06, 0.20) * slock

        # Left arm (idx 3:10 in upper): either pinning paper forward-down, erasing whiteboard high/mid, or calm carry!
        l_mode = torch.rand(k, device=self.dev, generator=self.gen)
        l_pin = (slock > 0.5) & (l_mode < 0.42)
        l_erase = (slock > 0.5) & (l_mode >= 0.42) & (l_mode < 0.80)
        # Pinning pose: shoulder_pitch [-0.85..-0.25], shoulder_roll [0.05..0.38], elbow [0.25..0.85]
        l_pin_q = torch.stack([
            -0.85 + 0.60 * torch.rand(k, device=self.dev, generator=self.gen),
            0.05 + 0.33 * torch.rand(k, device=self.dev, generator=self.gen),
            -0.25 + 0.50 * torch.rand(k, device=self.dev, generator=self.gen),
            0.25 + 0.65 * torch.rand(k, device=self.dev, generator=self.gen),
            -0.40 + 0.80 * torch.rand(k, device=self.dev, generator=self.gen),
            -0.25 + 0.60 * torch.rand(k, device=self.dev, generator=self.gen),
            -0.30 + 0.60 * torch.rand(k, device=self.dev, generator=self.gen),
        ], dim=1)
        # Erasing pose: shoulder_pitch [-1.25..-0.35], broader reach
        l_er_q = torch.stack([
            -1.25 + 0.90 * torch.rand(k, device=self.dev, generator=self.gen),
            0.02 + 0.45 * torch.rand(k, device=self.dev, generator=self.gen),
            -0.35 + 0.70 * torch.rand(k, device=self.dev, generator=self.gen),
            0.20 + 0.85 * torch.rand(k, device=self.dev, generator=self.gen),
            -0.50 + 1.00 * torch.rand(k, device=self.dev, generator=self.gen),
            -0.30 + 0.60 * torch.rand(k, device=self.dev, generator=self.gen),
            -0.35 + 0.70 * torch.rand(k, device=self.dev, generator=self.gen),
        ], dim=1)
        l_carry_q = torch.tensor([-0.25, 0.30, 0.0, 0.85, 0.0, 0.0, 0.0], device=self.dev)[None, :].repeat(k, 1)
        q_base[:, 3:10] = torch.where(l_pin[:, None], l_pin_q, torch.where(l_erase[:, None], l_er_q, l_carry_q))

        # Right arm (idx 10:17 in upper): drawing/pickup across full workspace (low table -> high wall board!)
        r_draw_q = torch.stack([
            -1.35 + 1.15 * torch.rand(k, device=self.dev, generator=self.gen),  # shoulder_pitch (high to low)
            -0.45 + 0.43 * torch.rand(k, device=self.dev, generator=self.gen),  # shoulder_roll
            -0.45 + 0.85 * torch.rand(k, device=self.dev, generator=self.gen),  # shoulder_yaw
            0.15 + 0.95 * torch.rand(k, device=self.dev, generator=self.gen),   # elbow
            -1.25 + 1.40 * torch.rand(k, device=self.dev, generator=self.gen),  # wrist_roll (fist OR tripod OR scoop!)
            -0.45 + 0.90 * torch.rand(k, device=self.dev, generator=self.gen),  # wrist_pitch
            -0.45 + 0.90 * torch.rand(k, device=self.dev, generator=self.gen),  # wrist_yaw
        ], dim=1)
        r_carry_q = torch.tensor([-0.25, -0.30, 0.0, 0.85, 0.0, 0.0, 0.0], device=self.dev)[None, :].repeat(k, 1)
        q_base[:, 10:17] = torch.where((slock > 0.5)[:, None], r_draw_q, r_carry_q)

        # Smooth continuous drawing / erasing wave amplitudes
        amp = torch.zeros(k, 17, device=self.dev)
        amp[:, 10:14] = (0.08 + 0.22 * torch.rand(k, 4, device=self.dev, generator=self.gen)) * slock[:, None]
        amp[:, 14:17] = (0.05 + 0.18 * torch.rand(k, 3, device=self.dev, generator=self.gen)) * slock[:, None]
        # Left arm sweeps during erasing; holds steady during pinning!
        amp[:, 3:7] = torch.where(l_erase[:, None], 0.12 + 0.25 * torch.rand(k, 4, device=self.dev, generator=self.gen), torch.zeros(k, 4, device=self.dev))
        freq = 0.6 + 1.8 * torch.rand(k, 17, device=self.dev, generator=self.gen)
        phase = torch.rand(k, 17, device=self.dev, generator=self.gen) * 2.0 * math.pi

        self.q_upper_base[ids] = q_base
        self.q_upper_amp[ids] = amp
        self.q_upper_freq[ids] = freq
        self.q_upper_phase[ids] = phase

        # Bimanual contact wrench targets (body-frame forces pushing ON the wrists!)
        wc = float(self.wrench_curric)
        # Right hand: drawing normal reaction (-X or +Z up to 10 N) + tangential friction drag (+/-4 N)
        fR = torch.zeros(k, 3, device=self.dev)
        fR[:, 0] = (-10.0 + 13.0 * torch.rand(k, device=self.dev, generator=self.gen)) * slock * wc
        fR[:, 1] = (-5.0 + 10.0 * torch.rand(k, device=self.dev, generator=self.gen)) * slock * wc
        fR[:, 2] = (-3.0 + 13.0 * torch.rand(k, device=self.dev, generator=self.gen)) * slock * wc
        # Left hand: paper pinning (+Z up to +15 N upward reaction!) OR erasing (-X/-Y/+Z up to 16 N!)
        fL = torch.zeros(k, 3, device=self.dev)
        fL[:, 0] = torch.where(l_erase, -14.0 + 8.0 * torch.rand(k, device=self.dev, generator=self.gen), (-4.0 + 8.0 * torch.rand(k, device=self.dev, generator=self.gen)) * l_pin.float()) * wc
        fL[:, 1] = torch.where(l_erase, -10.0 + 20.0 * torch.rand(k, device=self.dev, generator=self.gen), (-3.0 + 6.0 * torch.rand(k, device=self.dev, generator=self.gen)) * l_pin.float()) * wc
        fL[:, 2] = torch.where(l_pin, 4.0 + 11.0 * torch.rand(k, device=self.dev, generator=self.gen), torch.where(l_erase, -4.0 + 12.0 * torch.rand(k, device=self.dev, generator=self.gen), torch.zeros(k, device=self.dev))) * wc
        # Regime 3: amplify wrenches up to 16 N!
        fR = torch.where(m3[:, None], fR * 1.35, fR).clamp(-16.0, 16.0)
        fL = torch.where(m3[:, None], fL * 1.35, fL).clamp(-16.0, 16.0)
        self.f_hand_r_tgt[ids] = fR
        self.f_hand_l_tgt[ids] = fL
        self.hide_force_hint[ids] = torch.rand(k, device=self.dev, generator=self.gen) < 0.35

        # Re-anchor XY/yaw when transitioning into stance_lock
        s = body_state(self.qpos[ids], self.qvel[ids], self.default_q, self.qadr, self.vadr)
        self.anchor_xy[ids] = self.qpos[ids, :2]
        self.anchor_yaw[ids] = s["yaw"]

    def reset_ids(self, ids: torch.Tensor) -> None:
        k = len(ids)
        if k == 0:
            return
        drs = float(self.dr_scale)

        # ---- 1. Full 14-tensor Real-G1 GPU Domain Randomization ----
        g_sc = 1.0 + (0.04 + (torch.rand(k, device=self.dev, generator=self.gen) - 0.5) * 0.28) * drs
        g_sc = g_sc.clamp(0.90, 1.24)
        bm = self.body_mass0[None, :].repeat(k, 1)
        bi = self.body_inertia0[None, :, :].repeat(k, 1, 1)
        bp = self.body_ipos0[None, :, :].repeat(k, 1, 1)
        bsm = self.body_subtreemass0[None, :].repeat(k, 1)
        biw = self.body_invweight0_0[None, :, :].repeat(k, 1, 1)
        diw = self.dof_invweight0_0[None, :].repeat(k, 1)
        rmask = self.rob_body_mask[None, :]
        bm = torch.where(rmask, bm * g_sc[:, None], bm)
        bi = torch.where(rmask[:, :, None], bi * g_sc[:, None, None], bi)
        bsm = torch.where(rmask, bsm * g_sc[:, None], bsm)
        biw = torch.where(rmask[:, :, None], biw / g_sc[:, None, None], biw)
        diw = diw / g_sc[:, None]

        # Extra torso payload + CoM shift + L/R Revo 2 / marker / eraser wrist mass (+0..+0.45 kg)
        t_extra = torch.rand(k, device=self.dev, generator=self.gen) * 2.5 * drs
        bm[:, self.torso_bid] += t_extra
        bp[:, self.torso_bid, 0] += (-0.035 + 0.085 * torch.rand(k, device=self.dev, generator=self.gen)) * drs
        bp[:, self.torso_bid, 1] += (torch.rand(k, device=self.dev, generator=self.gen) - 0.5) * 0.05 * drs
        bp[:, self.torso_bid, 2] += (-0.03 + 0.07 * torch.rand(k, device=self.dev, generator=self.gen)) * drs
        bp[:, self.pelvis_bid, :2] += (torch.rand(k, 2, device=self.dev, generator=self.gen) - 0.5) * 0.03 * drs
        bm[:, self.lwrist_bid] += torch.rand(k, device=self.dev, generator=self.gen) * 0.45 * drs
        bm[:, self.rwrist_bid] += torch.rand(k, device=self.dev, generator=self.gen) * 0.40 * drs

        self.body_mass[ids] = bm
        self.body_inertia[ids] = bi
        self.body_ipos[ids] = bp
        self.body_subtreemass[ids] = bsm
        self.body_invweight0[ids] = biw
        self.dof_invweight0[ids] = diw

        # Gearbox damping / frictionloss / armature DR
        dd = self.dof_damping0[None, :].repeat(k, 1)
        df = self.dof_frictionloss0[None, :].repeat(k, 1)
        da = self.dof_armature0[None, :].repeat(k, 1)
        dd[:, 6:] += (0.05 + torch.rand(k, dd.shape[1] - 6, device=self.dev, generator=self.gen) * 0.75) * drs
        df[:, 6:] += (0.05 + torch.rand(k, df.shape[1] - 6, device=self.dev, generator=self.gen) * 0.55) * drs
        da[:, 6:] *= 1.0 + (torch.rand(k, da.shape[1] - 6, device=self.dev, generator=self.gen) - 0.5) * 0.45 * drs
        self.dof_damping[ids] = dd
        self.dof_frictionloss[ids] = df
        self.dof_armature[ids] = da

        # Actuator Kp / Kd / torque DR (incl. soft ankle compliance & wider arm Kp DR 0.70..1.40x)
        kp_sc = 1.0 + (torch.rand(k, NB, device=self.dev, generator=self.gen) - 0.5) * 0.36 * drs
        kd_sc = 1.0 + (torch.rand(k, NB, device=self.dev, generator=self.gen) - 0.5) * 0.45 * drs
        ank_kp = (1.0 + (-0.15 + (torch.rand(k, 4, device=self.dev, generator=self.gen) - 0.5) * 0.55) * drs).clamp(0.55, 1.15)
        ank_kd = (1.0 + (-0.10 + (torch.rand(k, 4, device=self.dev, generator=self.gen) - 0.5) * 0.65) * drs).clamp(0.45, 1.25)
        kp_sc[:, self.ankle_idx] = ank_kp
        kd_sc[:, self.ankle_idx] = ank_kd
        kp_sc[:, self.arm_idx] = (1.0 + (torch.rand(k, 14, device=self.dev, generator=self.gen) - 0.40) * 0.70 * drs).clamp(0.65, 1.45)
        tau_sc = 1.0 - torch.rand(k, NB, device=self.dev, generator=self.gen) * 0.18 * drs

        gn = self.gain0[None, :, :].repeat(k, 1, 1)
        bs = self.bias0[None, :, :].repeat(k, 1, 1)
        fr = self.forcerange0[None, :, :].repeat(k, 1, 1)
        gn[:, :, 0] *= kp_sc
        bs[:, :, 1] *= kp_sc
        bs[:, :, 2] *= kd_sc
        fr *= tau_sc[:, :, None]
        self.gain[ids] = gn
        self.bias[ids] = bs
        self.forcerange[ids] = fr

        # Floor friction + hard floor vs plush rug + subtle floor slope (+-2.5 deg)
        gf = self.geom_friction0[None, :, :].repeat(k, 1, 1)
        gs = self.geom_solref0[None, :, :].repeat(k, 1, 1)
        f_mu = (1.0 + ((0.38 + torch.rand(k, device=self.dev, generator=self.gen) * 0.97) - 1.0) * drs).clamp(0.38, 1.35)
        gf[:, self.floor_gid, 0] = f_mu
        is_rug = torch.rand(k, device=self.dev, generator=self.gen) < (0.50 * drs)
        self.is_rug[ids] = is_rug
        tc_hard = 0.014 + torch.rand(k, device=self.dev, generator=self.gen) * 0.012
        dr_hard = 0.90 + torch.rand(k, device=self.dev, generator=self.gen) * 0.15
        tc_rug = 0.030 + torch.rand(k, device=self.dev, generator=self.gen) * 0.048 * drs
        dr_rug = 0.50 + torch.rand(k, device=self.dev, generator=self.gen) * 0.40
        gs[:, self.floor_gid, 0] = torch.where(is_rug, tc_rug, tc_hard)
        gs[:, self.floor_gid, 1] = torch.where(is_rug, dr_rug, dr_hard)
        self.geom_friction[ids] = gf
        self.geom_solref[ids] = gs

        has_slope = torch.rand(k, device=self.dev, generator=self.gen) < (0.28 * drs)
        sl_r = torch.where(has_slope, (torch.rand(k, device=self.dev, generator=self.gen) - 0.5) * math.radians(5.0) * drs, torch.zeros(k, device=self.dev))
        sl_p = torch.where(has_slope, (torch.rand(k, device=self.dev, generator=self.gen) - 0.5) * math.radians(5.0) * drs, torch.zeros(k, device=self.dev))
        cr, sr = torch.cos(0.5 * sl_r), torch.sin(0.5 * sl_r)
        cp, sp = torch.cos(0.5 * sl_p), torch.sin(0.5 * sl_p)
        fq = torch.stack([cp * cr, cp * sr, sp * cr, -sp * sr], dim=1)
        nx = 2.0 * (fq[:, 1] * fq[:, 3] + fq[:, 0] * fq[:, 2])
        ny = 2.0 * (fq[:, 2] * fq[:, 3] - fq[:, 0] * fq[:, 1])
        nz = 1.0 - 2.0 * (fq[:, 1].square() + fq[:, 2].square())
        fnorm = torch.stack([nx, ny, nz], dim=1)
        self.floor_norm[ids] = fnorm
        self.mocap_pos[ids, self.floor_mocap_id] = -1.0 * fnorm
        self.mocap_quat[ids, self.floor_mocap_id] = fq

        # Latency 0..3 ticks + persistent IMU / encoder bias
        u_del = torch.rand(k, device=self.dev, generator=self.gen)
        d_t = torch.where(u_del < 0.15, 0, torch.where(u_del < 0.52, 1, torch.where(u_del < 0.86, 2, 3)))
        if drs < 0.5:
            d_t = d_t.clamp(max=2)
        self.delay_ticks[ids] = d_t
        gb = torch.zeros(k, 3, device=self.dev)
        gb[:, 0:2] = (torch.rand(k, 2, device=self.dev, generator=self.gen) - 0.5) * 0.08 * drs
        self.grav_bias[ids] = gb
        self.gyro_bias[ids] = (torch.rand(k, 3, device=self.dev, generator=self.gen) - 0.5) * 0.07 * drs
        self.q_bias[ids] = (torch.rand(k, NB, device=self.dev, generator=self.gen) - 0.5) * 0.04 * drs
        self.use_dq_lag[ids] = torch.rand(k, device=self.dev, generator=self.gen) < (0.15 * drs)

        # ---- 2. Initial spawn pose ----
        q0 = self.init_qpos0[None, :].repeat(k, 1)
        yaw0 = (torch.rand(k, device=self.dev, generator=self.gen) * 2.0 - 1.0) * math.pi
        pit0 = (torch.rand(k, device=self.dev, generator=self.gen) - 0.5) * 0.18 * drs
        rol0 = (torch.rand(k, device=self.dev, generator=self.gen) - 0.5) * 0.14 * drs
        cy, sy = torch.cos(0.5 * yaw0), torch.sin(0.5 * yaw0)
        cp0, sp0 = torch.cos(0.5 * pit0), torch.sin(0.5 * pit0)
        cr0, sr0 = torch.cos(0.5 * rol0), torch.sin(0.5 * rol0)
        q0[:, 3] = cy * cp0 * cr0 + sy * sp0 * sr0
        q0[:, 4] = cy * cp0 * sr0 - sy * sp0 * cr0
        q0[:, 5] = cy * sp0 * cr0 + sy * cp0 * sr0
        q0[:, 6] = sy * cp0 * cr0 - cy * sp0 * sr0
        q0[:, self.qadr] += (torch.rand(k, NB, device=self.dev, generator=self.gen) - 0.5) * 0.08 * drs

        self.qpos[ids] = q0
        self.qvel[ids] = (torch.rand(k, self.qvel.shape[1], device=self.dev, generator=self.gen) - 0.5) * 0.06 * drs
        self.ctrl[ids, :NB] = self.default_q[None, :]
        self.xfrc[ids] = 0.0

        self.ep_steps[ids] = 0
        self.next_cmd_step[ids] = torch.randint(120, 230, (k,), device=self.dev, generator=self.gen)
        self.next_push_step[ids] = torch.randint(90, 200, (k,), device=self.dev, generator=self.gen)
        self.last_act[ids] = 0.0
        self.prev_act[ids] = 0.0
        self.f_body[ids] = 0.0
        self.prev_f_body[ids] = 0.0
        self.prev_dq[ids] = 0.0
        self.tgt_hist[ids] = self.default_q[None, None, :]
        self.foot_air_time[ids] = 0.0
        self.was_foot_down[ids] = True
        self.pushed_grace[ids] = 0
        self.f_hand_r_b[ids] = 0.0
        self.f_hand_l_b[ids] = 0.0
        self.ep_max_tau[ids] = 0.0
        self.ep_max_ank[ids] = 0.0
        self.ep_max_wtau[ids] = 0.0
        self.ep_max_drift[ids] = 0.0

        self._sample_task_commands(ids, is_reset=True)
        # Always start q_upper_ref smoothly at default_q on reset (zero step-0 torque shock!)
        self.q_upper_ref[ids] = self.default_q[12:29][None, :]

        with wp.ScopedDevice(self.dev_str):
            mjw.forward(self.m, self.d)
        self.prev_foot_pos[ids] = self.site_xpos[ids][:, self.feet]
        o, _ = self._observe()
        self.hist[ids] = o[ids][:, None, :].expand(-1, self.history, -1)

    def reset_all(self) -> tuple[torch.Tensor, torch.Tensor]:
        self.reset_ids(torch.arange(self.n, device=self.dev))
        o, p = self._observe()
        return self.hist.clone(), p

    def _observe(self) -> tuple[torch.Tensor, torch.Tensor]:
        s = body_state(self.qpos, self.qvel, self.default_q, self.qadr, self.vadr)
        ye_cmd = torch.where(self.cmd_wz.abs() > 1e-4, (self.cmd_wz * 0.70).clamp(-0.70, 0.70), torch.zeros_like(self.cmd_wz))
        cmd = torch.stack([self.cmd_vx, self.cmd_vy, torch.sin(ye_cmd), torch.cos(ye_cmd)], dim=1)

        drs = float(self.dr_scale)
        ang_n = s["ang"] + self.gyro_bias + torch.randn(self.n, 3, device=self.dev, generator=self.gen) * (0.045 * drs)
        grav_n = s["grav"] + self.grav_bias + torch.randn(self.n, 3, device=self.dev, generator=self.gen) * (0.022 * drs)
        jq_n = s["jq"] + self.q_bias + torch.randn(self.n, NB, device=self.dev, generator=self.gen) * (0.008 * drs)
        jv_raw = torch.where(self.use_dq_lag[:, None], self.prev_dq, s["jv"])
        jv_n = jv_raw + torch.randn(self.n, NB, device=self.dev, generator=self.gen) * (0.15 * drs)
        s_obs = dict(s, ang=ang_n, grav=grav_n, jq=jq_n, jv=jv_n)

        # Clean 91-dim task slot (zero privileged info; strong clean features for squat height, pitch & upper pose!)
        slot = torch.zeros(self.n, 91, device=self.dev)
        z_feat = ((self.pelvis_z_cmd - 0.72) / 0.26).clamp(-1.2, 0.5)
        p_feat = (self.torso_pitch_cmd / 0.40).clamp(-0.5, 1.3)
        slot[:, 0] = z_feat
        slot[:, 1] = p_feat
        slot[:, 2] = self.stance_lock
        slot[:, 3:20] = (self.q_upper_ref - self.default_q[None, 12:29]).clamp(-2.5, 2.5)
        f_hint_mask = (~self.hide_force_hint).float()[:, None]
        fR_obs = (self.f_hand_r_b + torch.randn(self.n, 3, device=self.dev, generator=self.gen) * (1.2 * drs)) * f_hint_mask
        fL_obs = (self.f_hand_l_b + torch.randn(self.n, 3, device=self.dev, generator=self.gen) * (1.2 * drs)) * f_hint_mask
        slot[:, 20:23] = (fR_obs / 15.0).clamp(-1.5, 1.5)
        slot[:, 23:26] = (fL_obs / 15.0).clamp(-1.5, 1.5)
        # Replicate core posture commands across slots 26..34 for fast gradient flow from zero-init embed!
        slot[:, 26:30] = z_feat[:, None]
        slot[:, 30:34] = p_feat[:, None]

        zeros_fs = torch.zeros(self.n, FOOT_SCAN_DIM, device=self.dev)
        o = torch.nan_to_num(
            torch.cat([actor_obs(s_obs, cmd, self.last_act, slot), zeros_fs], dim=1),
            nan=0.0, posinf=10.0, neginf=-10.0,
        ).clamp(-15.0, 15.0)

        # Exact 220-dim privileged critic state
        gz = self._ground_z(self.qpos[:, 0:1], self.qpos[:, 1:2]).squeeze(-1)
        fpos = self.site_xpos[:, self.feet]
        fgz = self._ground_z(fpos[:, :, 0], fpos[:, :, 1])
        fh = (fpos[:, :, 2] - fgz - self.site_z0).clamp(-0.5, 1.0)
        slot_clean = slot.clone()
        slot_clean[:, 20:23] = (self.f_hand_r_b / 15.0).clamp(-1.5, 1.5)
        slot_clean[:, 23:26] = (self.f_hand_l_b / 15.0).clamp(-1.5, 1.5)
        o_clean = torch.nan_to_num(
            torch.cat([actor_obs(s, cmd, self.last_act, slot_clean), zeros_fs], dim=1),
            nan=0.0, posinf=10.0, neginf=-10.0,
        ).clamp(-15.0, 15.0)
        priv = torch.nan_to_num(
            torch.cat(
                [
                    o_clean,
                    s["lin"],
                    (s["z"] - gz)[:, None],
                    fh,
                    self.cmd_wz[:, None],
                    self.is_rug.float()[:, None],
                    self.delay_ticks.float()[:, None] / 3.0,
                    self.body_mass[:, self.torso_bid : self.torso_bid + 1] / 10.0,
                ],
                dim=1,
            ),
            nan=0.0, posinf=10.0, neginf=-10.0,
        ).clamp(-15.0, 15.0)
        return o, priv

    def step(self, action: torch.Tensor):
        raw = action.clamp(-8.0, 8.0)
        act_prev2 = self.prev_act
        act_prev1 = self.last_act
        self.prev_act = act_prev1
        self.last_act = raw
        prev_dq_snap = self.qvel[:, self.vadr].clone()

        # Smoothly slew pelvis_z_cmd & torso_pitch_cmd toward targets (realistic human squat speed ~0.22 m/s!)
        dz_step = (self.pelvis_z_tgt - self.pelvis_z_cmd).clamp(-0.0045, 0.0045)
        self.pelvis_z_cmd = (self.pelvis_z_cmd + dz_step).clamp(0.46, 0.78)
        dp_step = (self.torso_pitch_tgt - self.torso_pitch_cmd).clamp(-0.008, 0.008)
        self.torso_pitch_cmd = (self.torso_pitch_cmd + dp_step).clamp(-0.08, 0.42)

        # Animate smooth bimanual upper-body trajectories (drawing strokes / erasing / pinning)
        t_s = self.ep_steps.float() * self.dt
        q_up_des = self.q_upper_base + self.q_upper_amp * torch.sin(self.q_upper_freq * t_s[:, None] + self.q_upper_phase)
        q_up_des = q_up_des.clamp(self.lo[None, 12:29] + 0.08, self.hi[None, 12:29] - 0.08)
        self.q_upper_ref = self.q_upper_ref + (q_up_des - self.q_upper_ref).clamp(-0.045, 0.045)

        # Smoothly ramp external bimanual contact wrenches
        self.f_hand_r_b = 0.90 * self.f_hand_r_b + 0.10 * self.f_hand_r_tgt
        self.f_hand_l_b = 0.90 * self.f_hand_l_b + 0.10 * self.f_hand_l_tgt

        # Exact deployment RateLimiter
        self.prev_f_body = self.f_body.clone()
        delta = (raw - self.f_body).clamp(-self.jcap, self.jcap)
        rms = delta.square().mean(dim=1, keepdim=True).sqrt().clamp(min=1e-9)
        self.f_body = self.f_body + delta * (self.rcap / rms).clamp(max=1.0)

        # Hybrid action mapping with analytical knee-first squat prior (exact bit-for-bit match to wbc_balance.py!):
        #   - At pelvis_z_cmd >= 0.745 m: dz_sq = 0 -> exact default_q[:12] (zero shock vs real_sim2real_10hz!)
        #   - As pelvis_z_cmd lowers to 0.46 m: symmetric knee/hip/ankle squat prior carries vertical load so
        #     139 Nm knees do the crouching while 2x5020 waist differential stays cool (<12 Nm)!
        #   - Waist [12:15] keeps FULL 1.0*scale balance authority around commanded waist_yaw & upright pitch preload!
        #   - Arms [15:29]: EXACT pass-through of q_upper_ref[3:17] when stance_lock=1!
        dz_sq = (0.745 - self.pelvis_z_cmd).clamp(min=0.0, max=0.29)
        q_leg_ref = self.default_q[None, :12].repeat(self.n, 1)
        q_leg_ref[:, 0] -= 1.85 * dz_sq   # left_hip_pitch
        q_leg_ref[:, 3] += 3.55 * dz_sq   # left_knee
        q_leg_ref[:, 4] -= 1.70 * dz_sq   # left_ankle_pitch
        q_leg_ref[:, 6] -= 1.85 * dz_sq   # right_hip_pitch
        q_leg_ref[:, 9] += 3.55 * dz_sq   # right_knee
        q_leg_ref[:, 10] -= 1.70 * dz_sq  # right_ankle_pitch

        tgt_now = torch.empty(self.n, NB, device=self.dev)
        tgt_now[:, :12] = q_leg_ref + self.scale[None, :12] * self.f_body[:, :12]
        # Waist base: track commanded yaw + small torso_pitch bias, with full RL balance residual!
        w_base = torch.stack([
            self.q_upper_ref[:, 0],
            torch.zeros_like(self.q_upper_ref[:, 1]),
            0.35 * self.torso_pitch_cmd,
        ], dim=1)
        tgt_now[:, 12:15] = w_base + self.waist_res_scale[None, :] * self.f_body[:, 12:15]
        arm_trim = (1.0 - self.stance_lock)[:, None] * self.arm_walk_res_scale[None, :] * self.f_body[:, 15:29]
        tgt_now[:, 15:29] = self.q_upper_ref[:, 3:17] + arm_trim
        tgt_now = tgt_now.clamp(self.lo[None, :], self.hi[None, :])

        # Latency ring buffer (0..3 ticks)
        self.tgt_hist = torch.cat([tgt_now[:, None, :], self.tgt_hist[:, :-1, :]], dim=1)
        row_idx = torch.arange(self.n, device=self.dev)
        self.ctrl[:, :NB].copy_(self.tgt_hist[row_idx, self.delay_ticks])

        # Apply bimanual world-frame contact forces on left & right wrists!
        s_pre = body_state(self.qpos, self.qvel, self.default_q, self.qadr, self.vadr)
        cy, sy = torch.cos(s_pre["yaw"]), torch.sin(s_pre["yaw"])
        self.xfrc[:] = 0.0
        self.xfrc[:, self.rwrist_bid, 0] = cy * self.f_hand_r_b[:, 0] - sy * self.f_hand_r_b[:, 1]
        self.xfrc[:, self.rwrist_bid, 1] = sy * self.f_hand_r_b[:, 0] + cy * self.f_hand_r_b[:, 1]
        self.xfrc[:, self.rwrist_bid, 2] = self.f_hand_r_b[:, 2]
        self.xfrc[:, self.lwrist_bid, 0] = cy * self.f_hand_l_b[:, 0] - sy * self.f_hand_l_b[:, 1]
        self.xfrc[:, self.lwrist_bid, 1] = sy * self.f_hand_l_b[:, 0] + cy * self.f_hand_l_b[:, 1]
        self.xfrc[:, self.lwrist_bid, 2] = self.f_hand_l_b[:, 2]

        # Mid-episode command resampling (tests smooth squat <-> stand transitions!)
        resamp = self.ep_steps == self.next_cmd_step
        if bool(resamp.any()):
            rids = resamp.nonzero().squeeze(-1)
            self._sample_task_commands(rids, is_reset=False)
            self.next_cmd_step[rids] = self.ep_steps[rids] + torch.randint(130, 230, (len(rids),), device=self.dev, generator=self.gen)

        # Mid-episode shoves (stronger on Regime 3)
        hit = (self.ep_steps == self.next_push_step) & (self.dr_scale > 0.1)
        if bool(hit.any()):
            hids = hit.nonzero().squeeze(-1)
            nh = len(hids)
            ang_p = torch.rand(nh, device=self.dev, generator=self.gen) * 2.0 * math.pi
            is_r3 = (self.regime[hids] == 3).float()
            mag_p = (0.12 + (0.20 + 0.16 * is_r3) * torch.rand(nh, device=self.dev, generator=self.gen)) * self.dr_scale
            self.qvel[hids, 0] += torch.cos(ang_p) * mag_p
            self.qvel[hids, 1] += torch.sin(ang_p) * mag_p
            self.qvel[hids, 3:5] += (torch.rand(nh, 2, device=self.dev, generator=self.gen) - 0.5) * (0.50 + 0.25 * is_r3)[:, None] * self.dr_scale
            self.pushed_grace[hids] = 45
            self.next_push_step[hids] = self.ep_steps[hids] + torch.randint(140, 240, (nh,), device=self.dev, generator=self.gen)

        just_settled = self.pushed_grace == 1
        if bool(just_settled.any()):
            jids = just_settled.nonzero().squeeze(-1)
            self.anchor_xy[jids] = self.qpos[jids, :2]
            s_j = body_state(self.qpos[jids], self.qvel[jids], self.default_q, self.qadr, self.vadr)
            self.anchor_yaw[jids] = s_j["yaw"]
        self.pushed_grace = (self.pushed_grace - 1).clamp(min=0)

        with wp.ScopedDevice(self.dev_str):
            wp.capture_launch(self._graph)
        self.ep_steps += 1
        self.prev_dq = prev_dq_snap

        # ---- REWARDS ----
        s = body_state(self.qpos, self.qvel, self.default_q, self.qadr, self.vadr)
        rx, ry, rz = self.qpos[:, 0], self.qpos[:, 1], self.qpos[:, 2]
        gz = self._ground_z(rx[:, None], ry[:, None]).squeeze(-1)
        rel_z = rz - gz

        tq = self.xquat[:, self.torso_bid]
        torso_pitch, torso_roll = _quat_pitch_roll(tq)
        pelvis_up = (-s["grav"][:, 2]).clamp(-1.0, 1.0)

        jq = self.qpos[:, self.qadr]
        jv = self.qvel[:, self.vadr]
        jacc = (jv - prev_dq_snap) / self.dt
        tau = self.act_force[:, :NB]
        tau_norm = tau / self.tau_lim[None, :]

        # Track episode peaks
        self.ep_max_tau = torch.maximum(self.ep_max_tau, tau.abs().amax(dim=-1))
        self.ep_max_ank = torch.maximum(self.ep_max_ank, tau[:, ANKLE_IDX].abs().amax(dim=-1))
        self.ep_max_wtau = torch.maximum(self.ep_max_wtau, tau[:, WAIST_RP_IDX].abs().amax(dim=-1))

        # Feet kinematics
        fpos = self.site_xpos[:, self.feet]
        fgz = self._ground_z(fpos[:, :, 0], fpos[:, :, 1])
        fh = (fpos[:, :, 2] - fgz - self.site_z0).clamp(min=0.0)
        fvel = (fpos - self.prev_foot_pos) / self.dt
        self.prev_foot_pos = fpos.clone()
        fvel_xy = torch.hypot(fvel[:, :, 0], fvel[:, :, 1])
        down = fh < 0.025
        self.foot_air_time = torch.where(down, torch.zeros_like(self.foot_air_time), self.foot_air_time + self.dt)
        self.was_foot_down = down
        foot_dist_xy = torch.hypot(fpos[:, 0, 0] - fpos[:, 1, 0], fpos[:, 0, 1] - fpos[:, 1, 1])
        feet_too_close = (0.165 - foot_dist_xy).clamp(min=0.0)

        vb_x, vb_y, vb_z = s["lin"][:, 0], s["lin"][:, 1], s["lin"][:, 2]
        wx, wy, wz = s["ang"][:, 0], s["ang"][:, 1], s["ang"][:, 2]
        is_locked = self.stance_lock > 0.5
        is_stand = is_locked | ((self.cmd_vx.abs() < 0.02) & (self.cmd_vy.abs() < 0.02) & (self.cmd_wz.abs() < 0.02))
        unpushed_stand = is_stand & (self.pushed_grace == 0)

        xy_drift = torch.hypot(rx - self.anchor_xy[:, 0], ry - self.anchor_xy[:, 1])
        yaw_drift = torch.atan2(torch.sin(s["yaw"] - self.anchor_yaw), torch.cos(s["yaw"] - self.anchor_yaw)).abs()
        self.ep_max_drift = torch.where(unpushed_stand, torch.maximum(self.ep_max_drift, xy_drift), self.ep_max_drift)

        # (1) Pelvis Height Tracking (0.46 m deep squat -> 0.78 m tall stand!)
        z_err = rel_z - self.pelvis_z_cmd
        r_height = (
            8.0 * torch.exp(-(z_err / 0.055).square())
            + 4.5 * torch.exp(-(z_err / 0.018).square())
            - 22.0 * z_err.square()
        )

        # (2) Torso Pitch Tracking & Zero Roll
        p_err = torso_pitch - self.torso_pitch_cmd
        r_orient = (
            3.5 * torch.exp(-(p_err / 0.14).square())
            + 2.5 * torch.exp(-(torso_roll / 0.08).square())
            - 6.0 * p_err.square()
            - 12.0 * torso_roll.square()
        )

        # (3) Knee-First Squat Posture & Waist Thermal Protection!
        #     When crouching (dz_squat > 0), encourage symmetric knee flexion & keep waist_roll/pitch torque LOW!
        dz_sq = (self.stand - self.pelvis_z_cmd).clamp(min=0.0)
        q_knee_des = (0.67 + 2.75 * dz_sq).clamp(0.60, 2.15)
        knee_err = (jq[:, 3] - q_knee_des).square() + (jq[:, 9] - q_knee_des).square()
        knee_sym = (jq[:, 3] - jq[:, 9]).square()
        r_squat_form = 1.6 * torch.exp(-knee_err / 0.18) - 0.8 * knee_sym

        w_tau_abs = tau[:, WAIST_RP_IDX].abs()
        w_over = (w_tau_abs - 11.0).clamp(min=0.0)
        r_waist_thermal = -0.025 * (w_tau_abs / 15.0).square().sum(-1) - 0.12 * w_over.square().sum(-1) / 25.0

        # (4) Velocity & Yaw Tracking (Walking vs Locked Stance)
        v_err_sq = (vb_x - self.cmd_vx).square() + (vb_y - self.cmd_vy).square()
        w_err_sq = (wz - self.cmd_wz).square()
        spd_cmd = torch.hypot(self.cmd_vx, self.cmd_vy)
        r_vel = (
            4.5 * torch.exp(-v_err_sq / 0.09)
            + 2.5 * torch.exp(-v_err_sq / 0.018)
            - 3.5 * v_err_sq
            + 3.8 * torch.exp(-w_err_sq / 0.12)
            - 3.0 * w_err_sq
        )
        # Encourage real movement when walking is commanded
        v_along = (vb_x * self.cmd_vx + vb_y * self.cmd_vy) / spd_cmd.clamp(min=0.08)
        r_walk_prog = torch.where((~is_stand) & (spd_cmd > 0.10), 2.2 * (v_along / spd_cmd.clamp(min=0.15)).clamp(-0.5, 1.1), torch.zeros_like(rx))

        # (5) Statue-Still Drawing Stability (when stance_lock == 1: BOTH feet flat, minimal torso sway, zero drift!)
        both_down = (down[:, 0] & down[:, 1]).float()
        sway_sq = vb_x.square() + vb_y.square() + 0.5 * vb_z.square() + 0.35 * (wx.square() + wy.square() + wz.square())
        is_prec = (self.regime == 1).float()
        r_still = torch.where(
            unpushed_stand,
            (3.0 + 1.8 * is_prec) * both_down * torch.exp(-sway_sq / 0.008)
            + 2.4 * torch.exp(-(xy_drift / 0.045).square())
            + 1.8 * torch.exp(-(yaw_drift / 0.06).square())
            - (4.5 + 3.0 * is_prec) * sway_sq
            - 3.5 * xy_drift.square()
            - 2.0 * yaw_drift.square(),
            torch.zeros_like(rx),
        )

        # (6) Hardware Smoothness, Ankle Torque Protection & Foot Contact Hygiene
        leg_tau_norm = tau_norm[:, :12]
        ank_tau_abs = tau[:, ANKLE_IDX].abs()
        ank_over = (ank_tau_abs - 30.0).clamp(min=0.0)
        act_d1 = (raw[:, :15] - act_prev1[:, :15]).square().mean(-1)
        act_d2 = (raw[:, :15] - 2.0 * act_prev1[:, :15] + act_prev2[:, :15]).square().mean(-1)
        slip_pen = (down.float() * fvel_xy.square()).sum(-1)

        r_hw = (
            -0.60 * leg_tau_norm.square().mean(-1)
            - 1.40 * (leg_tau_norm.abs() - 0.55).clamp(min=0.0).square().sum(-1)
            - 0.20 * (ank_over / 10.0).square().sum(-1)
            - 0.35 * act_d1
            - 0.18 * act_d2
            - 0.012 * jv[:, :15].square().mean(-1)
            - 0.00018 * jacc[:, :15].square().mean(-1)
            - 1.8 * slip_pen
            - 14.0 * feet_too_close.square()
        )

        # Alive bonus & honest fall termination (NEVER false-triggers during deep 0.46 m squat or +24 deg lean!)
        min_safe_z = (self.pelvis_z_cmd - 0.16).clamp(min=0.30)
        fell = (
            (rel_z < min_safe_z)
            | (pelvis_up < 0.50)
            | (torso_roll.abs() > 0.65)
            | ((torso_pitch - self.torso_pitch_cmd).abs() > 0.65)
            | (~torch.isfinite(rx))
        )
        timed_out = self.ep_steps >= self.max_ep
        done = fell | timed_out

        r = 2.0 + r_height + r_orient + r_squat_form + r_waist_thermal + r_vel + r_walk_prog + r_still + r_hw
        r = torch.where(fell, r - 35.0, r)
        r = torch.nan_to_num(r, nan=-10.0, posinf=20.0, neginf=-40.0)

        # Collect rolling diagnostics on episode completion
        if bool(done.any()):
            dids = done.nonzero().squeeze(-1)
            dreg = self.regime[dids]
            dfell = fell[dids].float()
            self.m_tau_peak.extend(self.ep_max_tau[dids].detach().cpu().tolist())
            self.m_ank_peak.extend(self.ep_max_ank[dids].detach().cpu().tolist())
            for r_id, buf in ((0, self.m_squat_fell), (1, self.m_draw_fell), (2, self.m_walk_fell), (3, self.m_shove_fell)):
                m = dreg == r_id
                if bool(m.any()):
                    buf.extend(dfell[m].detach().cpu().tolist())
            m0d = dreg == 0
            if bool(m0d.any()):
                self.m_squat_wtau.extend(self.ep_max_wtau[dids[m0d]].detach().cpu().tolist())
            m1d = dreg == 1
            if bool(m1d.any()):
                self.m_draw_drift.extend(self.ep_max_drift[dids[m1d]].detach().cpu().tolist())

        # Per-step tracking diagnostics
        m0_a = self.regime == 0
        if bool(m0_a.any()):
            self.m_squat_zerr.append(float(z_err[m0_a].abs().mean().item() * 1000.0))
            self.m_squat_perr.append(float(math.degrees(p_err[m0_a].abs().mean().item())))
        m1_a = (self.regime == 1) & unpushed_stand
        if bool(m1_a.any()):
            self.m_draw_sway.append(float(torch.hypot(vb_x[m1_a], vb_y[m1_a]).mean().item() * 1000.0))
        m2_mv = (self.regime == 2) & (~is_stand)
        if bool(m2_mv.any()):
            self.m_walk_verr.append(float(torch.sqrt(v_err_sq[m2_mv]).mean().item()))

        o_pre, priv_pre = self._observe()
        self.hist = torch.cat([self.hist[:, 1:], o_pre[:, None, :]], dim=1)
        if bool(done.any()):
            self.reset_ids(done.nonzero().squeeze(-1))
        o_post, priv_post = self._observe()
        return self.hist.clone(), priv_post, priv_pre, r, done, timed_out


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Gantry-Free 29-DOF Crouch/Bend Bimanual Drawing WBC")
    ap.add_argument("--name", default="burn_the_chat/g1_draw_wbc_v1")
    ap.add_argument("--init", default="checkpoints/gold_real_g1_blind_10hz_20261215/model_final.pt")
    ap.add_argument("--out-ckpt", default="checkpoints/gold_g1_draw_wbc_v1/model_final.pt")
    ap.add_argument("--envs", type=int, default=2048)
    ap.add_argument("--iters", type=int, default=320)
    ap.add_argument("--lr", type=float, default=1.6e-4)
    ap.add_argument("--max-std", type=float, default=0.18)
    ap.add_argument("--init-std", type=float, default=0.14)
    ap.add_argument("--dr-start", type=float, default=0.35)
    ap.add_argument("--jcap", type=float, default=0.55)
    ap.add_argument("--rcap", type=float, default=0.22)
    ap.add_argument("--yield-ms", type=float, default=0.0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=20261220)
    args = ap.parse_args()

    # Enforce Landlord VRAM cap strictly!
    if "LANDLORD_VRAM_GB" in os.environ and torch.cuda.is_available():
        tot = torch.cuda.get_device_properties(0).total_memory / 2**30
        frac = min(0.95, float(os.environ["LANDLORD_VRAM_GB"]) / tot)
        torch.cuda.set_per_process_memory_fraction(frac)
        print(f"[LANDLORD] Applied torch VRAM cap: {os.environ['LANDLORD_VRAM_GB']} GB / {tot:.1f} GB (frac={frac:.3f})", flush=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device(args.device)
    out_dir = Path("runs") / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    gold_path = Path(args.out_ckpt)
    gold_path.parent.mkdir(parents=True, exist_ok=True)

    ck = torch.load(args.init, map_location="cpu", weights_only=False)
    a_init = dict(ck["args"])
    save_args = dict(a_init)

    env = RealG1DrawWBCEnv(n=args.envs, device=args.device, seed=args.seed, jcap=args.jcap, rcap=args.rcap)
    save_args.update(
        wbc_draw_v1=True,
        real_g1_pd=False,
        pd_mode="mjlab10hz_draw_w50",
        revo2=True,
        blind_sim2real=True,
        deploy_jcap=args.jcap,
        deploy_rcap=args.rcap,
        yaw_lock=False,
        pelvis_z_range=[0.46, 0.78],
        torso_pitch_range=[-0.08, 0.42],
        waist_res_frac=1.00,
        arm_walk_res_frac=0.20,
        squat_prior_gains=[1.85, 3.55, 1.70],
        deploy_kp=[round(float(x), 4) for x in env.deploy_kp],
        deploy_kd=[round(float(x), 4) for x in env.deploy_kd],
        deploy_action_scale=[round(float(x), 5) for x in env.deploy_action_scale],
        deploy_target_lo=[round(float(x), 4) for x in env.robot.target_lo[:NB]],
        deploy_target_hi=[round(float(x), 4) for x in env.robot.target_hi[:NB]],
    )

    has_sc = any(k.startswith("style_critic.") for k in ck["model"])
    student = ActorCritic(
        env.obs_dim,
        env.priv_dim,
        NB,
        a_init["history"],
        actor=a_init["actor"],
        predict=3 if a_init.get("predict") else 0,
        multi_critic=has_sc,
        **actor_kwargs(a_init, NB),
    ).to(dev)
    student.load_state_dict(ck["model"])

    # EXACT ZERO-SHOCK WARM-START FOR NEW TASK SLOT [97:188]:
    # Fold the old blind terrain-scan constant bias into actor.embed.bias, zero embed.weight[:, 97:188],
    # and set obs_norm[97:188] = (mean=0, var=1).
    # Result: on iter 0 actor is bit-for-bit identical to real_sim2real_10hz.pt (zero terrain-cliff hallucination!)
    # and PPO cleanly learns to read pelvis_z_cmd, torso_pitch_cmd, stance_lock, q_upper_ref, and force_hints!
    with torch.no_grad():
        x_blind = -student.obs_norm.mean[97:188] / torch.sqrt(student.obs_norm.var[97:188] + 1e-8)
        student.actor.embed.bias.add_(student.actor.embed.weight[:, 97:188] @ x_blind)
        student.actor.embed.weight[:, 97:188].zero_()
        student.obs_norm.mean[97:188].zero_()
        student.obs_norm.var[97:188].fill_(1.0)
        student.priv_norm.mean[97:188].zero_()
        student.priv_norm.var[97:188].fill_(1.0)

    init_std = torch.full((NB,), float(args.init_std), device=dev)
    init_std[15:] = min(0.08, float(args.init_std))
    student.log_std.data.copy_(torch.maximum(student.log_std.data, torch.log(init_std)).clamp(math.log(0.055), math.log(args.max_std)))

    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=1e-4)
    T = 24
    N = args.envs
    GAMMA, LAM, CLIP = 0.99, 0.95, 0.20

    hist, priv = env.reset_all()
    st_s = student.init_state(N, dev)
    t0 = time.time()

    print(
        f"=== G1_DRAW_WBC_V1 GANTRY-FREE TRAINING START ===\n"
        f"  init={args.init} | N={N} | iters={args.iters} | pelvis_z=[0.46, 0.78]m | out={gold_path}",
        flush=True,
    )

    for it in range(1, args.iters + 1):
        env.dr_scale = min(1.0, float(args.dr_start) + (1.0 - float(args.dr_start)) * float(it) / max(1.0, 0.45 * args.iters))
        env.squat_curric = min(1.0, 0.15 + 0.85 * float(it) / max(1.0, 0.35 * args.iters))
        env.wrench_curric = min(1.0, max(0.0, float(it - 15) / max(1.0, 0.30 * args.iters)))

        bo = torch.empty(T, N, 8, env.obs_dim, device=dev)
        bp = torch.empty(T, N, env.priv_dim, device=dev)
        ba = torch.empty(T, N, NB, device=dev)
        blp = torch.empty(T, N, device=dev)
        br = torch.empty(T, N, device=dev)
        bd = torch.empty(T, N, device=dev)
        bv = torch.empty(T, N, device=dev)
        breg = torch.empty(T, N, dtype=torch.long, device=dev)
        bst = torch.empty(T, N, *st_s.shape[1:], device=dev)

        student.eval()
        with torch.no_grad():
            for t in range(T):
                bo[t] = hist
                bp[t] = priv
                bst[t] = st_s
                breg[t] = env.regime
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    d, st_nxt = student.dist(hist, st_s, None)
                    val = student.value(priv)
                mu32 = d.mean.float()
                sd32 = d.stddev.float().clamp(min=0.04)
                d32 = torch.distributions.Normal(mu32, sd32)
                act = d32.sample()
                ba[t] = act
                blp[t] = d32.log_prob(act).sum(-1)
                bv[t] = val.float()

                hist, priv, _, rew, done, _ = env.step(act)
                br[t] = rew
                bd[t] = done.float()
                st_s = st_nxt
                if bool(done.any()):
                    st_s[done] = 0.0
                if args.yield_ms > 0:
                    time.sleep(args.yield_ms * 1e-3)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                nv = student.value(priv).float()
            adv = torch.zeros_like(br)
            gae = torch.zeros(N, device=dev)
            for t in reversed(range(T)):
                nxt = nv if t == T - 1 else bv[t + 1]
                gae = (br[t] + GAMMA * nxt * (1.0 - bd[t]) - bv[t]) + GAMMA * LAM * (1.0 - bd[t]) * gae
                adv[t] = gae
            ret = adv + bv
            for rk in range(4):
                mk = breg == rk
                if int(mk.sum().item()) > 32:
                    ak = adv[mk]
                    adv[mk] = (ak - ak.mean()) / (ak.std() + 1e-8)

        if it <= 12:
            student.priv_norm.update(bp.reshape(-1, env.priv_dim))

        student.train()
        fo = torch.nan_to_num(bo.reshape(-1, 8, env.obs_dim), nan=0.0, posinf=10.0, neginf=-10.0)
        fp = torch.nan_to_num(bp.reshape(-1, env.priv_dim), nan=0.0, posinf=10.0, neginf=-10.0)
        fa = ba.reshape(-1, NB)
        flp = blp.reshape(-1)
        fadv = adv.reshape(-1).clamp(-10.0, 10.0)
        fret = ret.reshape(-1)
        fst = bst.reshape(-1, *st_s.shape[1:])
        M = len(fo)
        mb = M // 8

        lr_now = args.lr * (0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * it / args.iters)))
        for g in opt.param_groups:
            g["lr"] = lr_now

        for _ in range(3):
            perm = torch.randperm(M, device=dev)
            for s0 in range(0, M, mb):
                idx = perm[s0 : s0 + mb]
                if it <= 8:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        val_pred = student.value(fp[idx])
                    loss = 0.5 * (val_pred.float() - fret[idx]).square().mean()
                else:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        d, _ = student.dist(fo[idx], fst[idx], None)
                        val_pred = student.value(fp[idx])
                        bal_l = student.balance_loss()
                        any_l = student.anytime_loss()
                    mu32 = d.mean.float()
                    sd32 = d.stddev.float().clamp(min=0.04)
                    d32 = torch.distributions.Normal(mu32, sd32)
                    lp_new = d32.log_prob(fa[idx]).sum(-1)
                    ratio = (lp_new - flp[idx]).clamp(-10.0, 10.0).exp()
                    surr = -torch.minimum(ratio * fadv[idx], ratio.clamp(1.0 - CLIP, 1.0 + CLIP) * fadv[idx]).mean()
                    ent = d32.entropy().sum(-1).mean()
                    vloss = 0.5 * (val_pred.float() - fret[idx]).square().mean()
                    loss = surr - 0.0018 * ent + vloss + 0.01 * bal_l.float() + 0.25 * any_l.float()
                if not torch.isfinite(loss):
                    continue
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(student.parameters(), 0.7)
                opt.step()

        frac_s = max(0.0, (float(it) / max(1.0, float(args.iters)) - 0.35) / 0.65)
        std_cap = 0.055 + (args.max_std - 0.055) * 0.5 * (1.0 + math.cos(math.pi * frac_s))
        student.log_std.data.clamp_(math.log(0.045), math.log(max(0.055, std_cap)))

        if it % 20 == 0 or it == 1 or it == args.iters:
            mins = (time.time() - t0) / 60.0
            mf = lambda xs: float(np.mean(xs)) if xs else 0.0
            pf = lambda xs, q: float(np.percentile(xs, q)) if xs else 0.0
            print(
                f"WBC it {it:3d}/{args.iters} {mins:4.1f}m dr={env.dr_scale:.2f} std={float(student.log_std.detach().exp().mean()):.3f} "
                f"SQT[f={100*mf(env.m_squat_fell):2.0f}% ze={mf(env.m_squat_zerr):4.1f}mm pe={mf(env.m_squat_perr):4.1f}d wtau={mf(env.m_squat_wtau):4.1f}Nm] "
                f"DRW[f={100*mf(env.m_draw_fell):2.0f}% sw={mf(env.m_draw_sway):4.1f}mm/s dr={mf(env.m_draw_drift):.3f}m] "
                f"WLK[f={100*mf(env.m_walk_fell):2.0f}% ve={mf(env.m_walk_verr):.2f}] "
                f"SHV[f={100*mf(env.m_shove_fell):2.0f}%] "
                f"PK[tau90={pf(env.m_tau_peak,90):4.1f}Nm ank90={pf(env.m_ank_peak,90):4.1f}Nm]",
                flush=True,
            )
            for buf in (
                env.m_squat_fell, env.m_squat_zerr, env.m_squat_perr, env.m_squat_wtau,
                env.m_draw_fell, env.m_draw_sway, env.m_draw_drift,
                env.m_walk_fell, env.m_walk_verr, env.m_shove_fell,
                env.m_tau_peak, env.m_ank_peak,
            ):
                buf.clear()

        if it % 40 == 0:
            payload = {"model": student.state_dict(), "args": save_args, "iter": it, "obs_version": OBS_VERSION}
            torch.save(payload, out_dir / f"model_it{it}.pt")
            torch.save(payload, out_dir / "model_latest.pt")

    final_payload = {"model": student.state_dict(), "args": save_args, "iter": args.iters, "obs_version": OBS_VERSION}
    torch.save(final_payload, out_dir / "model_final.pt")
    torch.save(final_payload, gold_path)
    (gold_path.parent / "args.json").write_text(json.dumps(save_args, indent=2), encoding="utf-8")
    print(f"=== G1_DRAW_WBC_V1_DONE -> {gold_path} ===", flush=True)


if __name__ == "__main__":
    main()
