#!/usr/bin/env python3
"""BURN THE CHAT — Live LLM -> Unitree G1 + BrainCo Revo 2 Physical Whiteboard Prompt Loop!

Usage examples:
  1) Preview any LLM prompt instantly (calls live Gemini / Anthropic / offline):
       python scripts/burn_the_chat_live.py --prompt "Explain how RL works in a flowchart" --target preview

  2) Run LLM prompt directly through our trained sim2real RL policy in MuJoCo (outputs H.264 MP4!):
       python scripts/burn_the_chat_live.py --prompt "Draw a cute rocket and write LAUNCH!" --target sim

  3) Interactive LIVE REAL G1 whiteboard loop (streams straight to g1_interactive_session.py on PC2!):
       python scripts/burn_the_chat_live.py --target g1 --board-w 0.24 --board-h 0.16

  4) Vision-in-the-loop (G1 looks at what YOU wrote/checked on the whiteboard and draws its reply!):
       python scripts/burn_the_chat_live.py --target g1 --read-board --prompt "Respond to what I checked on the board"
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from g1_draw.llm.whiteboard_agent import (
    WhiteboardPlan,
    plan_whiteboard_from_prompt,
    render_task_preview_png,
    save_task_strokes_json,
)


def _slug(s: str) -> str:
    out = re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")
    return (out[:36] or "whiteboard")


def _ssh_cmd(host: str, remote_cmd: str, timeout: float = 15.0) -> str:
    res = subprocess.run(
        ["ssh", "-o", "StrictHostKeyChecking=no", host, remote_cmd],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    return (res.stdout + "\n" + res.stderr).strip()


def _scp_to(local_path: Path, host: str, remote_path: str, timeout: float = 15.0) -> None:
    subprocess.run(
        ["scp", "-o", "StrictHostKeyChecking=no", str(local_path), f"{host}:{remote_path}"],
        check=True,
        timeout=timeout,
    )


def _scp_from(host: str, remote_path: str, local_path: Path, timeout: float = 15.0) -> bool:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    res = subprocess.run(
        ["scp", "-o", "StrictHostKeyChecking=no", f"{host}:{remote_path}", str(local_path)],
        capture_output=True,
        timeout=timeout,
    )
    return res.returncode == 0 and local_path.exists()


def _capture_g1_board_photo(host: str, out_jpg: Path) -> Optional[Path]:
    _ssh_cmd(host, "echo photo > /tmp/g1_cmd.txt; sleep 1.4")
    if _scp_from(host, "/tmp/d435_live.jpg", out_jpg):
        return out_jpg
    return None


def _execute_in_sim(plan: WhiteboardPlan, out_mp4: Path, checkpoint: Path) -> None:
    import torch
    from g1_draw.rl.ppo_trainer import load_checkpoint
    from g1_draw.rl.video_recorder import record_policy_episode_mp4
    from g1_draw.sim.configs import TOOLS, make_surface_preset

    pol, rms = None, None
    if checkpoint.exists():
        pol, rms, meta = load_checkpoint(checkpoint, device="cpu")
        print(f"[SIM] Loaded RL policy: {checkpoint} (update={meta.get('meta', {}).get('update')})", flush=True)
    else:
        print(f"[SIM] Checkpoint {checkpoint} not found -> running analytical baseline.", flush=True)

    surf = make_surface_preset("flat_whiteboard", width=plan.board_w, height=plan.board_h)
    res = record_policy_episode_mp4(
        out_mp4,
        surface=surf,
        tool=TOOLS["dry_erase"],
        task=plan.task,
        stage_label=f"LLM -> G1: {plan.prompt[:28]}",
        policy=pol,
        obs_rms=rms,
        device="cpu",
        calib_offset_m=(0.002, -0.001, 0.002),
        sway_amp_m=0.0025,
        frame_stride=10,
        fps=20,
        max_steps=9500,
    )
    print(
        f"[SIM DONE] {out_mp4} | Chamfer={res['chamfer_mm']:.2f}mm | Rec@1.5={res['recall_1_5mm']*100:.1f}% | "
        f"Rec@3={res['recall_3mm']*100:.1f}% | IoU={res['iou']:.2f} | Smudge={res['smudge_ratio']*100:.1f}% | "
        f"Slip={res['max_slip_mm']:.1f}mm {'(DROPPED)' if res['dropped'] else '(HELD)'}",
        flush=True,
    )


def _execute_on_real_g1(plan: WhiteboardPlan, strokes_json: Path, host: str, out_dir: Path, auto_confirm: bool) -> None:
    if not auto_confirm:
        ans = input(
            f"\n[REAL G1] Ready to stream '{plan.task.name}' ({plan.n_strokes} strokes, ~{plan.est_draw_secs:.0f}s) "
            f"to {host}? [Enter=YES / n=skip]: "
        ).strip().lower()
        if ans in ("n", "no"):
            print("[REAL G1] Skipped.", flush=True)
            return

    remote_json = "/tmp/g1_custom_strokes.json"
    print(f"[REAL G1] Uploading strokes -> {host}:{remote_json}...", flush=True)
    _scp_to(strokes_json, host, remote_json)
    _ssh_cmd(host, f"echo draw:file:{remote_json} > /tmp/g1_cmd.txt")
    print("[REAL G1] Drawing started! Monitoring /tmp/g1_status.txt...", flush=True)

    deadline = time.time() + max(90.0, plan.est_draw_secs * 2.5 + 30.0)
    while time.time() < deadline:
        time.sleep(2.5)
        st = _ssh_cmd(host, "cat /tmp/g1_status.txt 2>/dev/null")
        first = st.splitlines()[0].strip() if st else ""
        if first in ("DONE_DRAW", "ERR_DRAW", "ERROR", "ABORT_WATCHDOG", "DONE_RETRACT"):
            print(f"[REAL G1 STATUS]\n{st}", flush=True)
            break

    photo_local = out_dir / f"real_board_{_slug(plan.prompt)}.jpg"
    if _scp_from(host, "/tmp/d435_live.jpg", photo_local):
        print(f"[REAL G1] Saved post-draw whiteboard photo -> {photo_local}", flush=True)


def run_once(
    prompt: str,
    args: argparse.Namespace,
    out_dir: Path,
) -> WhiteboardPlan:
    board_img: Optional[Path] = None
    if args.read_board:
        if args.board_image is not None and args.board_image.exists():
            board_img = args.board_image
        elif args.target == "g1":
            print("[VISION] Capturing live whiteboard photo from G1 D435i...", flush=True)
            board_img = _capture_g1_board_photo(args.host, out_dir / "board_input_live.jpg")

    print(f"\n[LLM] Planning whiteboard scene for: '{prompt}'...", flush=True)
    plan = plan_whiteboard_from_prompt(
        prompt,
        board_w=args.board_w,
        board_h=args.board_h,
        provider=args.provider,
        model=args.model,
        board_image_path=board_img,
    )
    slug = _slug(prompt)
    preview_png = render_task_preview_png(plan, out_dir / f"preview_{slug}.png")
    strokes_json = save_task_strokes_json(plan, out_dir / f"strokes_{slug}.json")

    print(f"[PLAN] Provider: {plan.provider} | Kind: {plan.scene_json.get('kind')} | {plan.n_strokes} strokes (~{plan.est_draw_secs:.0f}s)")
    print(f"[PLAN] Summary:  {plan.spoken_summary}")
    print(f"[PLAN] Preview:  {preview_png}")
    print(f"[PLAN] Strokes:  {strokes_json}", flush=True)

    if args.target == "sim":
        _execute_in_sim(plan, out_dir / f"sim_{slug}.mp4", args.checkpoint)
    elif args.target == "g1":
        _execute_on_real_g1(plan, strokes_json, args.host, out_dir, auto_confirm=args.yes)
    return plan


def main() -> None:
    ap = argparse.ArgumentParser(description="BURN THE CHAT — Live LLM -> G1 Physical Whiteboard Prompt Loop")
    ap.add_argument("--prompt", type=str, default=None, help="Single prompt (omit for interactive REPL!)")
    ap.add_argument("--target", choices=["preview", "sim", "g1"], default="preview")
    ap.add_argument("--provider", choices=["auto", "gemini", "anthropic", "offline"], default="auto")
    ap.add_argument("--model", type=str, default=None)
    ap.add_argument("--board-w", type=float, default=0.24, help="Writable whiteboard width (m)")
    ap.add_argument("--board-h", type=float, default=0.16, help="Writable whiteboard height (m)")
    ap.add_argument("--host", type=str, default="unitree@192.168.123.164")
    ap.add_argument("--checkpoint", type=Path, default=Path("outputs/rl_precision_v3/best.pt"))
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/llm_whiteboard"))
    ap.add_argument("--read-board", action="store_true", help="Include live whiteboard photo for VLM read-back")
    ap.add_argument("--board-image", type=Path, default=None, help="Optional local whiteboard photo for VLM input")
    ap.add_argument("--yes", action="store_true", help="Auto-confirm sending strokes to real G1")
    args = ap.parse_args()

    # Fallback gracefully to v2 checkpoint if v3 hasn't finished yet
    if not args.checkpoint.exists() and Path("outputs/rl_precision_v2/best.pt").exists():
        args.checkpoint = Path("outputs/rl_precision_v2/best.pt")

    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.prompt:
        run_once(args.prompt, args, args.out_dir)
        return

    print("=" * 72)
    print(f"  BURN THE CHAT — LIVE LLM -> UNITREE G1 WHITEBOARD ({args.target.upper()})")
    print(f"  Board: {args.board_w*100:.0f}x{args.board_h*100:.0f}cm | Provider: {args.provider}")
    print("  Commands: type ANY prompt to draw, or :open :grasp :pickup :place :touchoff :photo :retract :quit")
    print("=" * 72)
    while True:
        try:
            line = input("\nPrompt > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting Burn The Chat loop.")
            break
        if not line:
            continue
        if line in (":q", ":quit", ":exit", "quit", "exit"):
            break
        if line.startswith(":") and args.target == "g1":
            cmd = line[1:].strip()
            print(f"[REAL G1] Sending '{cmd}'...", flush=True)
            _ssh_cmd(args.host, f"echo {cmd} > /tmp/g1_cmd.txt; sleep 1.5; cat /tmp/g1_status.txt 2>/dev/null")
            continue
        run_once(line, args, args.out_dir)


if __name__ == "__main__":
    main()
