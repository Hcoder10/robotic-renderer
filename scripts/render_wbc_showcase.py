#!/usr/bin/env python3
"""Render Gantry-Free 29-DOF Crouch/Bend/Balance Showcase MP4 & 3x3 Contact Sheet for `g1_draw_wbc_v1.pt`."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import cv2
import imageio.v2 as imageio
import mujoco
import numpy as np

sys.path.insert(0, "/home/cube/gameborn")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gameborn.mc.items import revo2_hands
from gameborn.revo2 import REAL_CONTACT_PHYSICS
from gameborn.spec import build
from g1_draw.control.wbc_balance import G1DrawWBCController, WBC_DEFAULT_Q


def main() -> None:
    ckpt = Path("/home/cube/gameborn/checkpoints/gold_g1_draw_wbc_v1/model_final.pt")
    out_dir = Path("/home/cube/burn-the-chat-g1/outputs/wbc_v1")
    out_dir.mkdir(parents=True, exist_ok=True)

    wbc = G1DrawWBCController(ckpt_path=ckpt, device="cpu")
    robot = build("g1", physics=REAL_CONTACT_PHYSICS, floor=True, add=(revo2_hands(articulated=False),), real_g1_pd=False)
    mjm = robot.model
    # Apply exact mjlab10hz_draw_w50 PD from checkpoint!
    for j in range(29):
        mjm.actuator_gainprm[j, 0] = float(wbc.kp[j])
        mjm.actuator_biasprm[j, 1] = -float(wbc.kp[j])
        mjm.actuator_biasprm[j, 2] = -float(wbc.kd[j])

    mjd = mujoco.MjData(mjm)
    mjd.qpos[:] = robot.init_qpos
    mjd.ctrl[:29] = WBC_DEFAULT_Q
    mujoco.mj_forward(mjm, mjd)

    pelvis_bid = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    lwrist_bid = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_yaw_link")
    rwrist_bid = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, "right_wrist_yaw_link")
    gyro_sid = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_SENSOR, "imu_ang_vel")
    gyro_adr = int(mjm.sensor_adr[gyro_sid])

    renderer = mujoco.Renderer(mjm, height=480, width=640)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = pelvis_bid
    cam.distance = 2.15
    cam.azimuth = 142.0
    cam.elevation = -14.0

    wbc.reset(pelvis_z_init=0.75, torso_pitch_init=0.0)
    frames = []
    stats = {"max_waist_tau_nm": 0.0, "min_pelvis_z_m": 1.0, "max_pelvis_z_m": 0.0, "max_ankle_tau_nm": 0.0, "fell": False}

    # 16-second (800 ticks @ 50Hz) gantry-free stress sequence:
    #   0..2.5s : Upright wall-board drawing (z=0.75m)
    #   2.5..6.5s: Deep athletic squat down to low coffee table (z=0.50m, pitch=+15 deg) + bimanual 8N pin & drawing!
    #   6.5..10.5s: Smooth rise to mid-desk (z=0.64m) + left-hand vigorous erasing sweep (10N wrench!)
    #   10.5..13.0s: Stand tall (z=0.76m)
    #   13.0..16.0s: Walk forward/strafe/stop gantry-free!
    q_up = WBC_DEFAULT_Q[12:29].copy()
    for tick in range(800):
        t = tick * 0.02
        vx = vy = wz = 0.0
        slock = 1.0
        fR = np.zeros(3)
        fL = np.zeros(3)

        if t < 2.5:
            label = "1. UPRIGHT WALL WHITEBOARD (z=0.75m, R-draw)"
            pz_tgt, tp_tgt = 0.75, 0.02
            q_up[3:10] = [-0.20, 0.28, 0.0, 0.78, 0.0, 0.0, 0.0]
            q_up[10:17] = [-0.85 + 0.18 * np.sin(2.5 * t), -0.22 + 0.16 * np.cos(1.8 * t), 0.0, 0.55 + 0.15 * np.sin(2.0 * t), 0.0, 0.10, 0.0]
            fR[:] = [-3.0, 1.0 * np.sin(2.5 * t), 0.0]
        elif t < 6.5:
            label = "2. DEEP SQUAT LOW COFFEE TABLE (z=0.50m, L-pin 8N + R-draw)"
            pz_tgt, tp_tgt = 0.50, 0.24
            q_up[3:10] = [-0.58, 0.18, 0.0, 0.45, 0.0, 0.25, 0.0]
            q_up[10:17] = [-0.62 + 0.14 * np.sin(3.0 * t), -0.18 + 0.16 * np.cos(2.2 * t), 0.0, 0.42 + 0.14 * np.sin(2.6 * t), -0.40, 0.25, 0.0]
            fR[:] = [-2.5, 1.5 * np.cos(3.0 * t), 2.5]
            fL[:] = [0.0, 0.0, 8.5]  # 8.5 N upward paper-pinning reaction!
        elif t < 10.5:
            label = "3. MID DESK BIMANUAL ERASE SWEEP (z=0.64m, L-erase 10N)"
            pz_tgt, tp_tgt = 0.14 if False else 0.64, 0.12
            q_up[3:10] = [-0.75 + 0.22 * np.sin(3.2 * t), 0.12 + 0.24 * np.cos(2.2 * t), 0.0, 0.48, 0.0, 0.0, 0.0]
            q_up[10:17] = [-0.25, -0.34, 0.0, 0.85, 0.0, 0.0, 0.0]
            fL[:] = [-6.5, 5.5 * np.sin(3.2 * t), 3.0]
        elif t < 13.0:
            label = "4. SMOOTH RISE TO TALL STAND (z=0.76m)"
            pz_tgt, tp_tgt = 0.76, 0.0
            q_up[3:10] = [-0.22, 0.28, 0.0, 0.78, 0.0, 0.0, 0.0]
            q_up[10:17] = [-0.22, -0.28, 0.0, 0.78, 0.0, 0.0, 0.0]
        else:
            label = "5. GANTRY-FREE WALK TO NEXT BOARD (vx=0.32m/s)"
            pz_tgt, tp_tgt = 0.74, 0.0
            slock = 0.0
            vx = 0.32 if t < 15.0 else 0.0
            q_up[3:10] = [-0.20, 0.28, 0.0, 0.80, 0.0, 0.0, 0.0]
            q_up[10:17] = [-0.20, -0.28, 0.0, 0.80, 0.0, 0.0, 0.0]

        quat = mjd.xquat[pelvis_bid].copy()
        gyro = mjd.sensordata[gyro_adr : gyro_adr + 3].copy()
        q29 = mjd.qpos[robot.qadr[:29]].copy()
        dq29 = mjd.qvel[robot.vadr[:29]].copy()

        tgt29 = wbc.step(
            pelvis_quat_wxyz=quat,
            pelvis_angvel_body=gyro,
            q_29=q29,
            dq_29=dq29,
            q_upper_ref_17=q_up,
            pelvis_z_tgt=pz_tgt,
            torso_pitch_tgt=tp_tgt,
            stance_lock=slock,
            cmd_vx=vx,
            cmd_vy=vy,
            cmd_wz=wz,
            f_hand_r_body=fR,
            f_hand_l_body=fL,
        )
        mjd.ctrl[:29] = tgt29
        mjd.xfrc_applied[:] = 0.0
        mjd.xfrc_applied[rwrist_bid, :3] = fR
        mjd.xfrc_applied[lwrist_bid, :3] = fL

        for _ in range(robot.physics.decimation):
            mujoco.mj_step(mjm, mjd)

        pz_now = float(mjd.xpos[pelvis_bid, 2])
        up_z = 1.0 - 2.0 * (mjd.xquat[pelvis_bid, 1] ** 2 + mjd.xquat[pelvis_bid, 2] ** 2)
        wtau = float(max(abs(mjd.actuator_force[13]), abs(mjd.actuator_force[14])))
        anktau = float(max(abs(mjd.actuator_force[4]), abs(mjd.actuator_force[5]), abs(mjd.actuator_force[10]), abs(mjd.actuator_force[11])))
        stats["min_pelvis_z_m"] = min(stats["min_pelvis_z_m"], pz_now)
        stats["max_pelvis_z_m"] = max(stats["max_pelvis_z_m"], pz_now)
        stats["max_waist_tau_nm"] = max(stats["max_waist_tau_nm"], wtau)
        stats["max_ankle_tau_nm"] = max(stats["max_ankle_tau_nm"], anktau)
        if pz_now < 0.34 or up_z < 0.50:
            stats["fell"] = True

        if tick % 2 == 0:
            renderer.update_scene(mjd, camera=cam)
            rgb = renderer.render().copy()
            cv2.rectangle(rgb, (0, 0), (640, 48), (18, 22, 30), -1)
            cv2.putText(rgb, label, (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (100, 235, 255), 1, cv2.LINE_AA)
            sub = f"pelvis_z={pz_now:.3f}m (cmd={pz_tgt:.2f}m) | waist_tau={wtau:4.1f}Nm | ankle_tau={anktau:4.1f}Nm | fell={stats['fell']}"
            cv2.putText(rgb, sub, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (215, 235, 220), 1, cv2.LINE_AA)
            frames.append(rgb)

    renderer.close()
    mp4 = out_dir / "DEMO_gantry_free_wbc_v1.mp4"
    imageio.mimsave(str(mp4), frames, fps=25, macro_block_size=1)
    idxs = np.linspace(0, len(frames) - 1, 9).astype(int)
    tiles = [cv2.resize(frames[i], (426, 320)) for i in idxs]
    sheet = np.vstack([np.hstack(tiles[0:3]), np.hstack(tiles[3:6]), np.hstack(tiles[6:9])])
    cv2.imwrite(str(out_dir / "DEMO_gantry_free_wbc_v1_sheet.jpg"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    (out_dir / "wbc_showcase_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"[WBC SHOWCASE] {json.dumps(stats)} -> {mp4}", flush=True)


if __name__ == "__main__":
    main()
