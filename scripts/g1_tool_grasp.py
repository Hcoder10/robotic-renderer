#!/usr/bin/env python3
"""Adaptive BrainCo Revo 2 Grasp Utility for Burn The Chat (Markers, Pencils, Whiteboard Eraser).

Uses rt/brainco/{left,right}/cmd (requires `~/g1-teleop/hands.sh start` running on PC2).
Usage on PC2 (unitree@192.168.123.164:~/burn-the-chat-g1):
  python3 scripts/g1_tool_grasp.py open           # Open right hand wide to insert marker/pencil
  python3 scripts/g1_tool_grasp.py grasp_expo     # Firm wrap for thick 16-22mm Expo/Quartet dry-erase marker
  python3 scripts/g1_tool_grasp.py grasp_slim     # Lateral pinch for 10-15mm slim marker / pen
  python3 scripts/g1_tool_grasp.py grasp_pencil   # Precision tripod for 6.5-9.5mm pencil
  python3 scripts/g1_tool_grasp.py tight          # Extra-tight marker grip (if slipping on board)
  python3 scripts/g1_tool_grasp.py open_left      # Open left hand wide to insert whiteboard eraser
  python3 scripts/g1_tool_grasp.py grasp_eraser   # Firm left-hand grip on VIZ-PRO / Expo felt eraser
  python3 scripts/g1_tool_grasp.py release        # Open both hands gently
"""
from __future__ import annotations

import sys
import time


def _send_hand(side: str, q_vals: list[float], dq: float = 0.45, repeats: int = 12) -> None:
    from unitree_sdk2py.core.channel import ChannelPublisher
    from unitree_sdk2py.idl.default import unitree_go_msg_dds__MotorCmd_
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorCmds_

    pub = ChannelPublisher(f"rt/brainco/{side}/cmd", MotorCmds_)
    pub.Init()
    time.sleep(0.15)
    cmds = []
    for qv in q_vals:
        c = unitree_go_msg_dds__MotorCmd_()
        c.q = float(qv)
        c.dq = float(dq)
        cmds.append(c)
    msg = MotorCmds_(cmds=cmds)
    for _ in range(repeats):
        pub.Write(msg)
        time.sleep(0.04)


def main() -> None:
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize

    mode = sys.argv[1].lower() if len(sys.argv) > 1 else "open"
    ChannelFactoryInitialize(0, "eth0")

    # BrainCo Revo 2 6-DOF order: [thumb_flex, thumb_opp, index, middle, ring, pinky] in [0=open .. 1=closed]
    if mode == "open":
        print("[TOOL GRASP] Opening RIGHT hand wide (insert marker/pencil diagonally across thumb-index web)...", flush=True)
        _send_hand("right", [0.05, 0.85, 0.05, 0.05, 0.05, 0.05], dq=0.50)
    elif mode == "open_left":
        print("[TOOL GRASP] Opening LEFT hand wide (place VIZ-PRO eraser handle inside palm)...", flush=True)
        _send_hand("left", [0.05, 0.85, 0.05, 0.05, 0.05, 0.05], dq=0.50)
    elif mode == "grasp_expo":
        print("[TOOL GRASP] Two-stage thick marker wrap (16-22mm Expo/Quartet) on RIGHT hand...", flush=True)
        _send_hand("right", [0.15, 0.90, 0.82, 0.86, 0.88, 0.88], dq=0.35, repeats=14)
        time.sleep(0.22)
        _send_hand("right", [0.72, 0.94, 0.86, 0.88, 0.90, 0.90], dq=0.35, repeats=14)
        print("[TOOL GRASP] Thick marker locked! Gently tug to confirm nib points forward & doesn't slip.", flush=True)
    elif mode == "grasp_slim":
        print("[TOOL GRASP] Lateral pinch wrap (10-15mm slim marker) on RIGHT hand...", flush=True)
        _send_hand("right", [0.20, 0.92, 0.88, 0.90, 0.92, 0.92], dq=0.35, repeats=14)
        time.sleep(0.22)
        _send_hand("right", [0.76, 0.96, 0.90, 0.92, 0.94, 0.94], dq=0.35, repeats=14)
        print("[TOOL GRASP] Slim marker locked!", flush=True)
    elif mode == "grasp_pencil":
        print("[TOOL GRASP] Precision tripod pinch (6.5-9.5mm pencil) on RIGHT hand...", flush=True)
        _send_hand("right", [0.22, 0.95, 0.92, 0.94, 0.95, 0.95], dq=0.35, repeats=14)
        time.sleep(0.22)
        _send_hand("right", [0.80, 0.98, 0.94, 0.95, 0.96, 0.96], dq=0.35, repeats=14)
        print("[TOOL GRASP] Pencil locked!", flush=True)
    elif mode == "tight":
        print("[TOOL GRASP] Extra-firm marker wrap on RIGHT hand...", flush=True)
        _send_hand("right", [0.84, 0.98, 0.96, 0.96, 0.97, 0.97], dq=0.35, repeats=16)
        print("[TOOL GRASP] Extra-firm wrap complete!", flush=True)
    elif mode == "grasp_eraser":
        print("[TOOL GRASP] Two-stage eraser wrap on LEFT hand (felt pad facing forward)...", flush=True)
        _send_hand("left", [0.15, 0.88, 0.78, 0.80, 0.80, 0.78], dq=0.35, repeats=14)
        time.sleep(0.22)
        _send_hand("left", [0.70, 0.92, 0.82, 0.84, 0.84, 0.82], dq=0.35, repeats=14)
        print("[TOOL GRASP] Left eraser locked! Gently tug to confirm.", flush=True)
    elif mode == "release":
        print("[TOOL GRASP] Releasing BOTH hands gently...", flush=True)
        _send_hand("right", [0.05, 0.70, 0.05, 0.05, 0.05, 0.05], dq=0.45)
        _send_hand("left", [0.05, 0.70, 0.05, 0.05, 0.05, 0.05], dq=0.45)
        print("[TOOL GRASP] Released.", flush=True)
    else:
        print(f"Unknown mode '{mode}'. Use: open | open_left | grasp_expo | grasp_slim | grasp_pencil | tight | grasp_eraser | release")


if __name__ == "__main__":
    main()
