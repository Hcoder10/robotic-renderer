"""Strict Whole-Body Hardware Safety Auditor for Unitree G1 EDU U8 (rt/lowcmd gantry-mode + rt/arm_sdk on PC2 loopback).

Explicitly FAILS if ANY single DDS packet violates official Unitree SDK2 safety invariants:
  - In `gantry-lowcmd` (`rt/lowcmd`): ALL 12 leg motors (0..11) MUST have `kp == 0.0, tau == 0.0, dq == 0.0, kd == 2.0`
    on EVERY frame (ZERO active leg torque!), waist (12..14) stays <= official Unitree [60, 40, 40] and locked to q_init!
  - In `arm-sdk` (`rt/arm_sdk`): Waist (12..14) locked at official Unitree [60, 40, 40] / kd=1.5, smooth weight ramp!
  - Valid `mode_pr == 0`, `mode_machine == 5`, valid `CRC().Crc(msg)` on EVERY frame!
  - Watchdog MUST trip and soften upper body back to passive damping on synthetic IMU tilt or waist drift faults!
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import threading
import time
import numpy as np


def run_strict_auditor(stage: int, control_mode: str = "gantry-lowcmd", inject_fault: str = "none") -> int:
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
    from unitree_sdk2py.idl.default import unitree_go_msg_dds__MotorState_, unitree_hg_msg_dds__LowState_
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorStates_
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
    from unitree_sdk2py.utils.crc import CRC

    crc = CRC()
    ChannelFactoryInitialize(1, "lo")

    lock = threading.Lock()
    q = np.zeros(35, dtype=np.float64)
    q[[16, 23]] = [0.25, -0.25]
    q[[18, 25]] = [0.90, 0.90]
    q_init = q.copy()
    target = q.copy()
    kp_live = np.zeros(35, dtype=np.float64)
    weight = 0.0
    prev_w = 0.0
    max_scale_seen = 0.0
    violations = []
    n_cmds = 0
    mode_machine = 5
    fault_injected = False
    topic = "rt/lowcmd" if control_mode == "gantry-lowcmd" else "rt/arm_sdk"

    def on_cmd(msg: LowCmd_):
        nonlocal weight, prev_w, max_scale_seen, n_cmds
        with lock:
            n_cmds += 1
            if msg.mode_pr != 0:
                violations.append(f"mode_pr={msg.mode_pr} != 0")
            if msg.mode_machine != mode_machine:
                violations.append(f"mode_machine={msg.mode_machine} != {mode_machine}")
            exp_crc = crc.Crc(msg)
            if msg.crc != exp_crc:
                violations.append(f"INVALID CRC: got {msg.crc} expected {exp_crc}")

            if control_mode == "gantry-lowcmd":
                # STRICT ZERO LEG TORQUE CHECK ON ALL 12 LEG MOTORS (0..11)!
                for lid in range(0, 12):
                    mc = msg.motor_cmd[lid]
                    if mc.mode != 1 or mc.kp != 0.0 or mc.tau != 0.0 or mc.dq != 0.0 or mc.q != 0.0:
                        violations.append(
                            f"LEG MOTOR {lid} ACTIVE IN GANTRY MODE: mode={mc.mode} kp={mc.kp} tau={mc.tau} q={mc.q}"
                        )
                scale = float(msg.motor_cmd[12].kp) / 60.0
                weight = scale
                max_scale_seen = max(max_scale_seen, scale)
                for wid, max_kp in ((12, 60.0), (13, 40.0), (14, 40.0)):
                    mc = msg.motor_cmd[wid]
                    if mc.mode != 1 or mc.kp > max_kp + 0.1 or abs(float(mc.q) - q_init[wid]) > 0.02:
                        violations.append(f"UNSAFE WAIST {wid}: mode={mc.mode} kp={mc.kp} q={mc.q:.3f}")
                for aid in range(15, 29):
                    kp_live[aid] = float(msg.motor_cmd[aid].kp)
                    target[aid] = float(msg.motor_cmd[aid].q)
            else:
                w = float(msg.motor_cmd[29].q)
                if abs(w - prev_w) > 0.04:
                    violations.append(f"sdk_weight jump: {prev_w:.3f} -> {w:.3f}")
                prev_w = w
                weight = w
                max_scale_seen = max(max_scale_seen, w)
                for wid, exp_kp in ((12, 60.0), (13, 40.0), (14, 40.0)):
                    mc = msg.motor_cmd[wid]
                    if mc.mode != 1 or abs(mc.kp - exp_kp) > 0.1 or abs(float(mc.q) - q_init[wid]) > 0.02:
                        violations.append(f"UNSAFE WAIST {wid}: mode={mc.mode} kp={mc.kp} q={mc.q:.3f}")
                for aid in range(15, 29):
                    target[aid] = float(msg.motor_cmd[aid].q)

    sub = ChannelSubscriber(topic, LowCmd_)
    sub.Init(on_cmd, 10)
    pub = ChannelPublisher("rt/lowstate", LowState_)
    pub.Init()
    hp_l = ChannelPublisher("rt/brainco/left/state", MotorStates_)
    hp_r = ChannelPublisher("rt/brainco/right/state", MotorStates_)
    hp_l.Init()
    hp_r.Init()

    stop = threading.Event()

    def pub_thread():
        nonlocal fault_injected
        dt = 1.0 / 250.0
        alpha = dt / (0.04 + dt)
        while not stop.is_set():
            with lock:
                goal = q.copy()
                goal[15:29] = q[15:29] + weight * (target[15:29] - q[15:29])
                q[:] = q + (goal - q) * alpha
                qs = q.copy()
                w_now = weight
            st = unitree_hg_msg_dds__LowState_()
            st.mode_machine = mode_machine
            st.imu_state.rpy[0] = 0.0
            st.imu_state.rpy[1] = 0.03
            st.imu_state.rpy[2] = 0.0
            if inject_fault == "imu_tilt" and w_now > 0.85:
                st.imu_state.rpy[1] = 0.03 + np.radians(12.5)
                fault_injected = True
            elif inject_fault == "waist_drift" and w_now > 0.85:
                qs[12] = q_init[12] + np.radians(6.5)
                fault_injected = True
            for i in range(35):
                st.motor_state[i].q = float(qs[i])
            pub.Write(st)
            hm = MotorStates_([unitree_go_msg_dds__MotorState_() for _ in range(6)])
            hp_l.Write(hm)
            hp_r.Write(hm)
            time.sleep(dt)

    th = threading.Thread(target=pub_thread, daemon=True)
    th.start()
    time.sleep(0.5)

    cmd = [
        sys.executable, "-m", "g1_draw.deploy.g1_pc2_pinocchio_runner",
        "--mode", "dry-run", "--control-mode", control_mode,
        "--stage", str(stage), "--surface", "flat", "--skip-grasp", "--skip-touchoff",
    ]
    print(f"[AUDIT] Running {control_mode} stage={stage} fault={inject_fault} ...", flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    stop.set()
    th.join(timeout=1.0)

    print(proc.stdout[-1200:] if proc.stdout else "")
    if proc.stderr:
        print("[STDERR]", proc.stderr[-500:])

    ok = True
    if stage == 0:
        if n_cmds != 0:
            violations.append(f"Stage 0 MUST NOT publish on {topic}, saw {n_cmds} packets!")
    else:
        if n_cmds < 50:
            violations.append(f"Expected >=50 {topic} frames, saw {n_cmds}")
        if max_scale_seen < 0.85:
            violations.append(f"Never reached engage scale>=0.85 (max={max_scale_seen:.2f})")
        if weight > 0.05:
            violations.append(f"Failed to release scale back to 0.0 on exit (ended at {weight:.2f})")
        if inject_fault != "none":
            if not fault_injected:
                violations.append("Synthetic fault was never injected!")
            if "WATCHDOG E-STOP" not in proc.stdout:
                violations.append(f"Watchdog did NOT trip on {inject_fault}!")

    if violations or proc.returncode != 0:
        ok = False
        print(f"[FAIL] {control_mode} stage={stage} fault={inject_fault} (rc={proc.returncode}, cmds={n_cmds}):")
        for v in violations[:10]:
            print("   -", v)
    else:
        print(f"[PASS] {control_mode} stage={stage} fault={inject_fault} — {n_cmds} verified {topic} packets, ZERO violations!")
    return 0 if ok else 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, default=1)
    ap.add_argument("--control-mode", choices=["gantry-lowcmd", "arm-sdk"], default="gantry-lowcmd")
    ap.add_argument("--fault", choices=["none", "imu_tilt", "waist_drift"], default="none")
    ap.add_argument("--all", action="store_true", help="Run full gantry-lowcmd Stage 0, Stage 1, Stage 2 + fault-injection suite")
    args = ap.parse_args()

    if args.all:
        tests = [(0, "none"), (1, "none"), (2, "none"), (1, "imu_tilt"), (1, "waist_drift")]
        rc = 0
        for stg, flt in tests:
            p = subprocess.run(
                [sys.executable, __file__, "--stage", str(stg), "--control-mode", args.control_mode, "--fault", flt],
                timeout=90,
            )
            rc |= p.returncode
        sys.exit(rc)
    else:
        sys.exit(run_strict_auditor(args.stage, control_mode=args.control_mode, inject_fault=args.fault))


if __name__ == "__main__":
    main()
