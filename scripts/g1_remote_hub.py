#!/usr/bin/env python3
"""Zero-power Unitree G1 Handheld Remote Hub for Burn The Chat.

Listens passively to `rt/lowstate` wireless_remote (sends ZERO body motor commands while idle!):
  - L1    : OPEN right BrainCo Revo 2 hand
  - R1    : TIGHT GRASP right BrainCo Revo 2 hand
  - Y     : Cycle big bold whiteboard prompt (HI G1 / HELLO / BURN / G1 / AI / HI)
  - START : Launch g1_burn_the_chat_deploy.py into WAIT_HOLD (auto-numbered MP4 + CSV!)
  - Inside deploy: L1=OPEN, R1=GRASP, Y=PROMPT, A=START, X=RERUN from standing, B=E-STOP -> returns safely here!
  - SELECT (while idle) : Exit hub cleanly.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

from g1_draw.deploy.g1_burn_the_chat_deploy import (
    DirectCycloneLowStateReader,
    decode_remote_buttons,
)

PROMPTS = ["openui_intro", "ROBOTIC RENDERER", "HI G1", "G1"]


def _send_right_hand(pub_r, qs, dq: float = 1.0, reps: int = 12) -> None:
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorCmd_, MotorCmds_
    m = MotorCmds_(
        cmds=[MotorCmd_(mode=0, q=float(qv), dq=float(dq), tau=0.0, kp=0.0, kd=0.0, reserve=[0, 0, 0]) for qv in qs]
    )
    for _ in range(reps):
        pub_r.Write(m)
        time.sleep(0.03)


def _open_right_hand(pub_r) -> None:
    # Stage 1: lift thumb out first so it never snags index finger, then open all 6 cleanly
    _send_right_hand(pub_r, [0.0, 0.0, 0.5, 0.5, 0.5, 0.5], dq=1.0, reps=8)
    _send_right_hand(pub_r, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dq=1.0, reps=18)


def _grasp_right_hand(pub_r) -> None:
    # 2-stage fingertips/pinch lock: wrap fingers around marker FIRST (thumb clear), THEN clamp thumb down!
    _send_right_hand(pub_r, [0.15, 0.72, 0.88, 0.90, 0.90, 0.88], dq=0.95, reps=12)
    time.sleep(0.10)
    _send_right_hand(pub_r, [0.82, 0.92, 0.90, 0.92, 0.92, 0.90], dq=0.95, reps=16)
def _next_run_idx() -> int:
    idx = 10
    while Path(f"/tmp/g1_live_ink_{idx}.mp4").exists() or Path(f"/tmp/g1_live_ink_{idx}.log").exists():
        idx += 1
    return idx


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iface", default="eth0")
    ap.add_argument("--marker-mode", default="fingertips", choices=["fingertips", "photo_fist"])
    ap.add_argument("--duration-s", type=float, default=380.0)
    args = ap.parse_args()

    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorCmds_

    ChannelFactoryInitialize(0, args.iface)
    pub_r = ChannelPublisher("rt/brainco/right/cmd", MotorCmds_)
    pub_r.Init()

    reader = DirectCycloneLowStateReader(iface=args.iface)
    reader.start()
    time.sleep(0.4)

    p_idx = 0
    child: subprocess.Popen | None = None
    prev = decode_remote_buttons(reader.snapshot()["remote"])
    print(
        f"[REMOTE HUB] Standby (0 body power) | marker={args.marker_mode} | prompt='{PROMPTS[p_idx]}'\n"
        "  L1=OPEN hand | R1=TIGHT GRASP | Y=Cycle Prompt | START=WAIT_HOLD | A=START | X=RERUN | B=E-STOP",
        flush=True,
    )

    try:
        while True:
            if child is not None:
                rc = child.poll()
                if rc is None:
                    time.sleep(0.15)
                    continue
                print(f"[REMOTE HUB] Deploy run exited (rc={rc}) -> back in safe 0-power standby!", flush=True)
                child = None
                time.sleep(0.6)
                prev = decode_remote_buttons(reader.snapshot()["remote"])

            snap = reader.snapshot()
            btns = decode_remote_buttons(snap["remote"])
            if btns["L1"] and not prev["L1"]:
                _open_right_hand(pub_r)
                print("[HUB L1] Right hand -> OPEN (2-stage thumb-first)", flush=True)
            if btns["R1"] and not prev["R1"]:
                _grasp_right_hand(pub_r)
                print("[HUB R1] Right hand -> 2-STAGE TIGHT GRASP (fingers -> thumb lock)", flush=True)
            if btns["Y"] and not prev["Y"]:
                p_idx = (p_idx + 1) % len(PROMPTS)
                print(f"[HUB Y] Next prompt -> '{PROMPTS[p_idx]}'", flush=True)
            if btns["START"] and not prev["START"]:
                run_n = _next_run_idx()
                log_p = Path(f"/tmp/g1_live_ink_{run_n}.log")
                mp4_p = Path(f"/tmp/g1_live_ink_{run_n}.mp4")
                csv_p = Path(f"/tmp/g1_live_ink_{run_n}.csv")
                cmd = [
                    sys.executable, "-u", "-m", "g1_draw.deploy.g1_burn_the_chat_deploy",
                    "--stage", "2", "--release-mode", "--allow-air-start", "--allow-fallback-surface",
                    "--no-hands", "--marker-mode", args.marker_mode, "--arm-pd", "B",
                    "--grav-ff", "0.95", "--grav-scale", "1.13", "--n-probes", "1",
                    "--duration-s", str(args.duration_s), "--prompt", PROMPTS[p_idx],
                    "--record-video", str(mp4_p), "--trace-csv", str(csv_p),
                ]
                print(f"[HUB START] Launching Live Ink #{run_n} ('{PROMPTS[p_idx]}') -> {log_p}", flush=True)
                env = os.environ.copy()
                env["PYTHONPATH"] = ".:src"
                f_log = log_p.open("w", encoding="utf-8")
                child = subprocess.Popen(cmd, cwd=str(Path.home() / "burn-the-chat-g1"), env=env, stdout=f_log, stderr=subprocess.STDOUT)
            prev = dict(btns)
            time.sleep(0.03)
    finally:
        reader.stop()


if __name__ == "__main__":
    main()
