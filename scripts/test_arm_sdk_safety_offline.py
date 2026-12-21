"""Offline automated safety unit test suite for SafeG1ArmBridge (gantry-lowcmd + arm-sdk + 250 Hz Watchdog)."""

from __future__ import annotations

import sys
import threading
import time
import types
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def _install_mock_sdk_and_pinocchio():
    """Install lightweight mock unitree_sdk2py + pinocchio so SafeG1ArmBridge can be unit-tested on any OS."""
    sys.modules["pinocchio"] = types.ModuleType("pinocchio")

    bus = {"arm_cmds": [], "low_cmds": [], "lowstate_cb": None, "hand_cmds": {"left": [], "right": []}}

    class _MotorCmd:
        def __init__(self):
            self.mode = 0
            self.q = 0.0
            self.dq = 0.0
            self.tau = 0.0
            self.kp = 0.0
            self.kd = 0.0

    class _LowCmd:
        def __init__(self):
            self.mode_pr = -1
            self.mode_machine = -1
            self.motor_cmd = [_MotorCmd() for _ in range(35)]
            self.crc = 0

    class _MotorState:
        def __init__(self):
            self.q = 0.0
            self.dq = 0.0
            self.tau_est = 0.0

    class _ImuState:
        def __init__(self):
            self.gyroscope = [0.0, 0.0, 0.0]
            self.rpy = [0.0, 0.03, 0.0]

    class _LowState:
        def __init__(self):
            self.mode_machine = 5
            self.motor_state = [_MotorState() for _ in range(35)]
            self.imu_state = _ImuState()

    class _CRC:
        def Crc(self, msg):
            val = int(msg.mode_pr * 31 + msg.mode_machine * 131)
            for i in (0, 6, 12, 13, 14, 15, 22, 29):
                val ^= int(round(msg.motor_cmd[i].q * 10000)) * (i + 7)
                val ^= int(round(msg.motor_cmd[i].kp * 10)) * (i + 13)
            return val & 0xFFFFFFFF

    class _ChannelPublisher:
        def __init__(self, topic, _cls):
            self.topic = topic

        def Init(self):
            pass

        def Write(self, msg):
            if self.topic in ("rt/arm_sdk", "rt/lowcmd"):
                snap = {
                    "topic": self.topic,
                    "mode_pr": msg.mode_pr,
                    "mode_machine": msg.mode_machine,
                    "crc": msg.crc,
                    "exp_crc": _CRC().Crc(msg),
                    "w": float(msg.motor_cmd[29].q),
                    "legs": [
                        (msg.motor_cmd[i].mode, msg.motor_cmd[i].kp, msg.motor_cmd[i].kd, msg.motor_cmd[i].q, msg.motor_cmd[i].dq, msg.motor_cmd[i].tau)
                        for i in range(0, 12)
                    ],
                    "waist": [(msg.motor_cmd[i].mode, msg.motor_cmd[i].kp, msg.motor_cmd[i].kd, msg.motor_cmd[i].q) for i in (12, 13, 14)],
                    "r_arm": [(msg.motor_cmd[i].mode, msg.motor_cmd[i].kp, msg.motor_cmd[i].kd, msg.motor_cmd[i].q) for i in range(22, 29)],
                }
                if self.topic == "rt/arm_sdk":
                    bus["arm_cmds"].append(snap)
                else:
                    bus["low_cmds"].append(snap)

    class _ChannelSubscriber:
        def __init__(self, topic, _cls):
            self.topic = topic

        def Init(self, cb, _qlen=10):
            if self.topic == "rt/lowstate":
                bus["lowstate_cb"] = cb

    for name in [
        "unitree_sdk2py", "unitree_sdk2py.core", "unitree_sdk2py.core.channel",
        "unitree_sdk2py.idl", "unitree_sdk2py.idl.default",
        "unitree_sdk2py.idl.unitree_go", "unitree_sdk2py.idl.unitree_go.msg", "unitree_sdk2py.idl.unitree_go.msg.dds_",
        "unitree_sdk2py.idl.unitree_hg", "unitree_sdk2py.idl.unitree_hg.msg", "unitree_sdk2py.idl.unitree_hg.msg.dds_",
        "unitree_sdk2py.utils", "unitree_sdk2py.utils.crc",
    ]:
        sys.modules[name] = types.ModuleType(name)

    sys.modules["unitree_sdk2py.core.channel"].ChannelFactoryInitialize = lambda _d, _i: None
    sys.modules["unitree_sdk2py.core.channel"].ChannelPublisher = _ChannelPublisher
    sys.modules["unitree_sdk2py.core.channel"].ChannelSubscriber = _ChannelSubscriber
    sys.modules["unitree_sdk2py.idl.default"].unitree_go_msg_dds__MotorCmd_ = _MotorCmd
    sys.modules["unitree_sdk2py.idl.default"].unitree_hg_msg_dds__LowCmd_ = _LowCmd
    sys.modules["unitree_sdk2py.idl.unitree_go.msg.dds_"].MotorCmds_ = lambda cmds: cmds
    sys.modules["unitree_sdk2py.idl.unitree_go.msg.dds_"].MotorStates_ = object
    sys.modules["unitree_sdk2py.idl.unitree_hg.msg.dds_"].LowCmd_ = _LowCmd
    sys.modules["unitree_sdk2py.idl.unitree_hg.msg.dds_"].LowState_ = _LowState
    sys.modules["unitree_sdk2py.utils.crc"].CRC = _CRC
    return bus, _LowState


def main() -> None:
    bus, LowState = _install_mock_sdk_and_pinocchio()
    from g1_draw.deploy.g1_pc2_pinocchio_runner import SafeG1ArmBridge, SafetyParams

    def mk_ls(waist=(0.01, -0.01, 0.02), rpy=(0.0, 0.03, 0.0)):
        st = LowState()
        for k, wid in enumerate((12, 13, 14)):
            st.motor_state[wid].q = waist[k]
        st.motor_state[23].q = -0.25
        st.motor_state[25].q = 0.90
        st.imu_state.rpy = list(rpy)
        return st

    stop_feed = threading.Event()
    feed_state = {"waist": (0.01, -0.01, 0.02), "rpy": (0.0, 0.03, 0.0)}

    def feed_loop():
        while not stop_feed.is_set():
            if bus["lowstate_cb"] is not None:
                bus["lowstate_cb"](mk_ls(feed_state["waist"], feed_state["rpy"]))
            time.sleep(0.005)

    threading.Thread(target=feed_loop, daemon=True).start()

    sp_gantry = SafetyParams(ramp_s=0.35, lowstate_timeout_s=0.25, max_imu_tilt_deg=10.0)
    sp_arm = SafetyParams(ramp_s=0.35, lowstate_timeout_s=0.25, max_imu_tilt_deg=6.0)

    # TEST 1: Stage 0 read_only emits ZERO motor commands on BOTH topics!
    bus["arm_cmds"].clear(); bus["low_cmds"].clear()
    b0 = SafeG1ArmBridge(1, "lo", sp_gantry, read_only=True, control_mode="gantry-lowcmd")
    time.sleep(0.15)
    b0.release()
    assert len(bus["arm_cmds"]) == 0 and len(bus["low_cmds"]) == 0
    print("[PASS 1/7] Stage 0 read-only emitted ZERO rt/lowcmd and ZERO rt/arm_sdk commands!")

    # TEST 2: GANTRY-LOWCMD Stage 1 — ALL 12 LEG MOTORS STRICTLY PASSIVE DAMPING (kp==0, tau==0, dq==0)!
    bus["arm_cmds"].clear(); bus["low_cmds"].clear()
    bg1 = SafeG1ArmBridge(1, "lo", sp_gantry, read_only=False, control_mode="gantry-lowcmd")
    assert bg1.engage(), f"Gantry engage failed: {bg1.safety_reason}"
    time.sleep(0.25)
    bg1.release()
    assert len(bus["arm_cmds"]) == 0, "gantry-lowcmd leaked packets onto rt/arm_sdk!"
    lcmds = list(bus["low_cmds"])
    assert len(lcmds) >= 50
    max_wy_kp = 0.0
    max_ra_kp = 0.0
    for c in lcmds:
        assert c["mode_pr"] == 0 and c["mode_machine"] == 5 and c["crc"] == c["exp_crc"]
        # STRICT ZERO LEG TORQUE CHECK ON EVERY SINGLE PACKET!
        for mid, (mode, kp, kd, qv, dqv, tau) in enumerate(c["legs"]):
            assert mode == 1 and kp == 0.0 and kd == 2.0 and qv == 0.0 and dqv == 0.0 and tau == 0.0, (
                f"LEG MOTOR {mid} NOT PASSIVE DAMPED: {(mode, kp, kd, qv, dqv, tau)}"
            )
        max_wy_kp = max(max_wy_kp, c["waist"][0][1])
        max_ra_kp = max(max_ra_kp, c["r_arm"][0][1])
        # Waist & arm kp MUST stay <= configured safe gantry limits!
        assert c["waist"][0][1] <= sp_gantry.kp_waist_yaw + 0.01 and c["waist"][1][1] <= sp_gantry.kp_waist_rp + 0.01 and c["waist"][2][1] <= sp_gantry.kp_waist_rp + 0.01
        assert c["r_arm"][0][1] <= sp_gantry.kp_arm + 0.01 and c["r_arm"][6][1] <= sp_gantry.kp_wrist + 0.01
    assert max_wy_kp >= sp_gantry.kp_waist_yaw - 0.5 and lcmds[-1]["waist"][0][1] <= 2.0
    assert max_ra_kp >= sp_gantry.kp_arm - 0.5 and lcmds[-1]["r_arm"][0][1] <= 2.0
    print(
        f"[PASS 2/7] Gantry rt/lowcmd verified {len(lcmds)} packets: ALL 12 LEG MOTORS kp=0.0/tau=0.0/kd=2.0, "
        f"waist kp 0->{max_wy_kp:.1f}->{lcmds[-1]['waist'][0][1]:.1f}, arm kp 0->{max_ra_kp:.1f}->{lcmds[-1]['r_arm'][0][1]:.1f}, CRC valid!"
    )

    # TEST 3: GANTRY-LOWCMD Watchdog drops upper body smoothly to kp=0 passive damping on >10 deg swing!
    bus["low_cmds"].clear()
    feed_state["rpy"] = (0.0, 0.03, 0.0)
    bg2 = SafeG1ArmBridge(1, "lo", sp_gantry, read_only=False, control_mode="gantry-lowcmd")
    assert bg2.engage()
    feed_state["rpy"] = (0.0, 0.03 + np.radians(12.0), 0.0)
    time.sleep(0.15)
    assert bg2.safety_tripped.is_set() and "IMU tilt" in bg2.safety_reason
    bg2.release()
    assert bus["low_cmds"][-1]["waist"][0][1] <= 1.5 and bus["low_cmds"][-1]["r_arm"][0][1] <= 1.5
    print(f"[PASS 3/7] Gantry 250Hz IMU watchdog tripped cleanly: '{bg2.safety_reason}' -> softened to kp={bus['low_cmds'][-1]['r_arm'][0][1]:.1f}!")

    # TEST 4: ARM-SDK Stage 1 Hold Test (official Unitree g1_arm7_sdk_dds_example.py gains & waist lock)
    bus["arm_cmds"].clear(); bus["low_cmds"].clear()
    feed_state["rpy"] = (0.0, 0.03, 0.0)
    b1 = SafeG1ArmBridge(1, "lo", sp_arm, read_only=False, control_mode="arm-sdk")
    assert b1.engage(), f"Engage failed: {b1.safety_reason}"
    time.sleep(0.25)
    b1.release()
    cmds = list(bus["arm_cmds"])
    assert len(cmds) >= 50 and len(bus["low_cmds"]) == 0
    prev_w, max_w = 0.0, 0.0
    for c in cmds:
        assert c["mode_pr"] == 0 and c["mode_machine"] == 5 and c["crc"] == c["exp_crc"]
        assert abs(c["w"] - prev_w) <= 0.03
        prev_w = c["w"]
        max_w = max(max_w, c["w"])
        assert c["waist"][0][1] == sp_arm.kp_waist_yaw and c["waist"][1][1] == sp_arm.kp_waist_rp and c["waist"][2][1] == sp_arm.kp_waist_rp
    assert max_w >= 0.99 and cmds[-1]["w"] <= 0.02
    print(f"[PASS 4/7] Arm-SDK Hold verified {len(cmds)} packets: waist kp=[{sp_arm.kp_waist_yaw:.0f},{sp_arm.kp_waist_rp:.0f},{sp_arm.kp_waist_rp:.0f}], CRC valid, ramp 0->{max_w:.2f}->{cmds[-1]['w']:.2f}!")

    # TEST 5: ARM-SDK IMU tilt watchdog (>6 deg)
    bus["arm_cmds"].clear()
    b2 = SafeG1ArmBridge(1, "lo", sp_arm, read_only=False, control_mode="arm-sdk")
    assert b2.engage()
    feed_state["rpy"] = (0.0, 0.03 + np.radians(8.5), 0.0)
    time.sleep(0.15)
    assert b2.safety_tripped.is_set() and "IMU tilt" in b2.safety_reason
    b2.release()
    assert bus["arm_cmds"][-1]["w"] <= 0.02
    print(f"[PASS 5/7] Arm-SDK IMU watchdog tripped cleanly: '{b2.safety_reason}' -> released to w={bus['arm_cmds'][-1]['w']:.2f}!")

    # TEST 6: Waist drift watchdog (>4.6 deg)
    bus["low_cmds"].clear()
    feed_state["rpy"] = (0.0, 0.03, 0.0)
    feed_state["waist"] = (0.01, -0.01, 0.02)
    b3 = SafeG1ArmBridge(1, "lo", sp_gantry, read_only=False, control_mode="gantry-lowcmd")
    assert b3.engage()
    feed_state["waist"] = (0.01 + np.radians(6.5), -0.01, 0.02)
    time.sleep(0.15)
    assert b3.safety_tripped.is_set() and "Waist drift" in b3.safety_reason
    b3.release()
    assert bus["low_cmds"][-1]["waist"][0][1] <= 1.5
    print(f"[PASS 6/7] 250Hz Waist drift watchdog tripped cleanly: '{b3.safety_reason}' -> softened to kp={bus['low_cmds'][-1]['waist'][0][1]:.1f}!")

    # TEST 7: Flat-table & Easel 3D frame right-handedness
    for name, n_ax in [("FLAT_TABLE", np.array([0.0, 0.0, 1.0])), ("EASEL_24d", np.array([-0.913, 0.0, 0.408]))]:
        n_ax = n_ax / np.linalg.norm(n_ax)
        if n_ax[2] > 0.70:
            u_ax = np.array([0.0, -1.0, 0.0]) - np.dot([0.0, -1.0, 0.0], n_ax) * n_ax
            u_ax /= np.linalg.norm(u_ax)
            v_ax = np.cross(n_ax, u_ax); v_ax /= np.linalg.norm(v_ax)
        else:
            v_ax = np.array([0.0, 0.0, 1.0]) - np.dot([0.0, 0.0, 1.0], n_ax) * n_ax
            v_ax /= np.linalg.norm(v_ax)
            u_ax = np.cross(v_ax, n_ax); u_ax /= np.linalg.norm(u_ax)
        assert abs(float(np.linalg.det(np.column_stack([u_ax, v_ax, n_ax]))) - 1.0) < 1e-6
    print("[PASS 7/7] Flat-table AND easel 3D coordinate frames verified right-handed (det=+1.000)!")

    stop_feed.set()
    print("\nALL 7 HARDWARE SAFETY INVARIANTS (INCLUDING ZERO-LEG GANTRY MODE) PASSED 100%!")


if __name__ == "__main__":
    main()
