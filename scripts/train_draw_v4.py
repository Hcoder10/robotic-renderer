#!/usr/bin/env python3
"""48-Worker Parallel Free-Base Zero-Dot Drawing & Bimanual Pin/Erase PPO Trainer (Burn The Chat v4).

Runs genuine FREE-BASE 29-DOF G1 (`fix_pelvis_base=False` driven by `g1_draw_wbc_v1.pt`) across 48
parallel MuJoCo workers on cube's 64 CPU cores + fast GPU PPO updates, explicitly optimizing:
  A. Zero-dot continuous strokes (high `stroke_continuity`, zero `mid_stroke_drops`, `dot_fragmentation -> 1.0`).
  B. Any size/position/height/tilt board/paper (`z=0.45..1.28 m`) + any marker/pen/pencil (`6.5..22 mm`, 3 grasps).
  C. Bimanual left-hand adaptive paper pinning (<1 mm loose-paper drift) + whiteboard erasing.
  D. True gantry-free 29-DOF balance even when squatting/bending down to low tables!
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from g1_draw.control.surface_actions import erase_whiteboard_region, replace_paper_sheet
from g1_draw.control.wbc_balance import G1DrawWBCController, default_wbc_ckpt_path
from g1_draw.corpus.ui_widgets import (
    build_openui_barchart_task,
    build_openui_card_task,
    build_openui_flowchart_task,
)
from g1_draw.rl.drawing_env_v4 import DrawV4Config, G1ZeroDotDrawEnv
from g1_draw.sim.configs import SurfaceConfig, ToolConfig, TOOLS, select_grasp_for_diameter, revo2_grasp_profile


class RunningMeanStd:
    def __init__(self, shape: int, eps: float = 1e-4) -> None:
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = float(eps)

    def update(self, x: np.ndarray) -> None:
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        b_mean = np.mean(arr, axis=0)
        b_var = np.var(arr, axis=0)
        b_cnt = float(arr.shape[0])
        delta = b_mean - self.mean
        tot = self.count + b_cnt
        new_mean = self.mean + delta * (b_cnt / tot)
        m_a = self.var * self.count
        m_b = b_var * b_cnt
        m2 = m_a + m_b + (delta ** 2) * (self.count * b_cnt / tot)
        self.mean = new_mean
        self.var = np.maximum(m2 / tot, 1e-6)
        self.count = tot

    def normalize(self, x: np.ndarray) -> np.ndarray:
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -8.0, 8.0).astype(np.float32)

    def state_dict(self) -> Dict[str, Any]:
        return {"mean": self.mean.tolist(), "var": self.var.tolist(), "count": self.count}

    def load_state_dict(self, d: Dict[str, Any]) -> None:
        self.mean = np.asarray(d["mean"], dtype=np.float64)
        self.var = np.asarray(d["var"], dtype=np.float64)
        self.count = float(d["count"])


class DrawActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256) -> None:
        super().__init__()
        self.actor_net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, act_dim),
        )
        self.critic_net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, 1),
        )
        # Tiny orthogonal init on actor head -> starts strictly at our printer-crisp zero-residual classical baseline!
        nn.init.orthogonal_(self.actor_net[-1].weight, gain=0.005)
        nn.init.zeros_(self.actor_net[-1].bias)
        self.log_std = nn.Parameter(torch.full((act_dim,), math.log(0.14)))

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Returns pre-tanh latent mean `mu_raw`, std, and value (exact TanhNormal without clipped-tail bias!)
        mu_raw = self.actor_net(obs).clamp(-3.5, 3.5)
        std = self.log_std.exp().clamp(0.03, 0.35)
        val = self.critic_net(obs).squeeze(-1)
        return mu_raw, std, val

    def sample_and_logprob(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu_raw, std, val = self.forward(obs)
        dist = torch.distributions.Normal(mu_raw, std)
        u = dist.rsample().clamp(-4.5, 4.5)
        act = torch.tanh(u)
        log_det = torch.log(1.0 - act.square() + 1e-6).sum(-1)
        lp = dist.log_prob(u).sum(-1) - log_det
        return act, u, lp, val

    def evaluate_latent(self, obs: torch.Tensor, u: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu_raw, std, val = self.forward(obs)
        dist = torch.distributions.Normal(mu_raw, std)
        act = torch.tanh(u)
        log_det = torch.log(1.0 - act.square() + 1e-6).sum(-1)
        lp = dist.log_prob(u).sum(-1) - log_det
        ent = dist.entropy().sum(-1)
        return lp, ent, val

    @torch.no_grad()
    def act_deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.actor_net(obs).clamp(-3.5, 3.5))


def _worker_loop(conn, cfg_dict: Dict[str, Any], seed: int) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    cfg = DrawV4Config(**cfg_dict)
    env = G1ZeroDotDrawEnv(cfg=cfg, seed=seed)
    while True:
        cmd, data = conn.recv()
        if cmd == "reset":
            obs, info = env.reset()
            conn.send((obs, info))
        elif cmd == "step":
            obs, rew, term, trunc, info = env.step(data)
            final_obs = obs.copy() if trunc and (not term) else None
            if term or trunc:
                term_info = dict(info)
                obs, _ = env.reset()
                info = {"terminal_info": term_info}
            conn.send((obs, rew, bool(term), bool(trunc), final_obs, info))
        elif cmd == "close":
            env.close()
            conn.close()
            break


class SubprocVecEnv:
    def __init__(self, n_envs: int, cfg_dict: Dict[str, Any], seed: int = 100) -> None:
        self.n_envs = n_envs
        ctx = mp.get_context("spawn")
        self.conns = []
        self.procs = []
        for i in range(n_envs):
            p_conn, c_conn = ctx.Pipe()
            p = ctx.Process(target=_worker_loop, args=(c_conn, cfg_dict, seed + i * 97), daemon=True)
            p.start()
            c_conn.close()
            self.conns.append(p_conn)
            self.procs.append(p)

    def reset(self) -> np.ndarray:
        for c in self.conns:
            c.send(("reset", None))
        obs = [c.recv()[0] for c in self.conns]
        return np.stack(obs, axis=0)

    def step(self, actions: np.ndarray):
        for c, a in zip(self.conns, actions):
            c.send(("step", a))
        res = [c.recv() for c in self.conns]
        obs = np.stack([r[0] for r in res], axis=0)
        rews = np.array([r[1] for r in res], dtype=np.float32)
        terms = np.array([r[2] for r in res], dtype=np.float32)
        truncs = np.array([r[3] for r in res], dtype=np.float32)
        final_obs = [r[4] for r in res]
        infos = [r[5] for r in res]
        return obs, rews, terms, truncs, final_obs, infos

    def close(self) -> None:
        for c in self.conns:
            try:
                c.send(("close", None))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=3.0)


def _make_tool_with_diam(kind: str, diam_mm: float) -> ToolConfig:
    bt = TOOLS[kind]
    gs = select_grasp_for_diameter(diam_mm)
    return ToolConfig(**{
        **bt.__dict__,
        "barrel_radius": diam_mm / 2000.0,
        "grasp_style": gs,
        "revo2_grasp_q": revo2_grasp_profile(gs, diam_mm),
    })


def evaluate_and_render_showcase(
    policy: DrawActorCritic,
    obs_rms: RunningMeanStd,
    out_dir: Path,
    wbc_ckpt: Optional[str],
    fix_pelvis_base: bool,
    tag: str = "final",
) -> Dict[str, Any]:
    """Run deterministic free-base showcase across 3 diverse surfaces/grasps/bimanual modes & render MP4 + sheet!"""
    out_dir.mkdir(parents=True, exist_ok=True)
    vid_dir = out_dir / "videos"
    vid_dir.mkdir(parents=True, exist_ok=True)

    wbc = None if fix_pelvis_base else G1DrawWBCController(ckpt_path=Path(wbc_ckpt) if wbc_ckpt else None, device="cpu")
    cfg = DrawV4Config(
        fix_pelvis_base=fix_pelvis_base,
        wbc_ckpt_path=wbc_ckpt,
        domain_randomize=False,
        max_steps=6500,
    )
    env = G1ZeroDotDrawEnv(cfg=cfg, seed=777, wbc_controller=wbc)
    policy.eval()

    scenarios = [
        (
            "low_table_expo_powerfist",
            SurfaceConfig(kind="flat_whiteboard", width=0.28, height=0.19, center=(0.34, -0.06, 0.56), tilt_from_vertical_rad=1.52, yaw_rad=0.10),
            _make_tool_with_diam("dry_erase", 18.0),
            build_openui_card_task(0.28, 0.19, title="BURN CHAT", subtitle="PICK ONE:", buttons=[("DRAW", "A"), ("ERASE", "B")], sketch_name="robot"),
            True,   # also demo bimanual erase!
            False,
        ),
        (
            "wall_board_slim_pinch",
            SurfaceConfig(kind="whiteboard", width=0.38, height=0.26, center=(0.42, -0.05, 1.02), tilt_from_vertical_rad=0.05, yaw_rad=-0.12),
            _make_tool_with_diam("dry_erase", 11.8),
            build_openui_flowchart_task(0.38, 0.26, nodes=["OBS", "RL", "G1"]),
            True,   # also demo bimanual erase!
            False,
        ),
        (
            "paper_desk_pencil_tripod_bimanual",
            SurfaceConfig(kind="paper_desk", width=0.26, height=0.19, center=(0.35, -0.05, 0.72), tilt_from_vertical_rad=1.55, yaw_rad=0.06, desk_friction_mu=0.18),
            _make_tool_with_diam("pencil", 7.6),
            build_openui_barchart_task(0.26, 0.19, title="G1 V4", labels=["V1", "V2", "V3", "V4"], values=[0.42, 0.70, 0.86, 0.98]),
            False,
            True,   # also demo bimanual sheet swap!
        ),
    ]

    summary: Dict[str, Any] = {}
    all_frames: List[np.ndarray] = []

    for name, surf, tool, task, do_erase, do_swap in scenarios:
        obs, _ = env.reset(seed=777, surface=surf, tool=tool, task=task)
        frames: List[np.ndarray] = []
        frame_i = 0

        def _cap(sim_obj):
            nonlocal frame_i
            if frame_i % 3 == 0:
                main_rgb = sim_obj.render("observer_cam", width=640, height=480)
                pip_rgb = sim_obj.render_hand_closeup(width=192, height=144)
                comp = main_rgb.copy()
                # Overlay canvas thumbnail bottom-left + hand closeup top-right
                cv_thumb = cv2.resize(sim_obj.canvas.rgb, (192, 144), interpolation=cv2.INTER_AREA)
                comp[10:154, 640 - 202 : 640 - 10] = pip_rgb
                comp[480 - 154 : 480 - 10, 10:202] = cv_thumb
                hdr = f"{name} | {tool.grasp_style} ({tool.diameter_mm:.1f}mm) | z={surf.center[2]*100:.0f}cm | pelvis={sim_obj.get_pelvis_state()[0][2]*100:.0f}cm"
                cv2.rectangle(comp, (0, 0), (640, 26), (18, 22, 30), -1)
                cv2.putText(comp, hdr, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (110, 235, 255), 1, cv2.LINE_AA)
                frames.append(comp)
            frame_i += 1

        max_drift = 0.0
        max_wtau = 0.0
        import mujoco as _mj
        _lf_id = _mj.mj_name2id(env.sim.model, _mj.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
        _rf_id = _mj.mj_name2id(env.sim.model, _mj.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
        _lf0 = env.sim.data.xpos[_lf_id].copy()
        _rf0 = env.sim.data.xpos[_rf_id].copy()
        max_foot_draw = 0.0
        for _ in range(cfg.max_steps):
            with torch.no_grad():
                ot = torch.from_numpy(obs_rms.normalize(obs)).unsqueeze(0)
                act = policy.act_deterministic(ot).squeeze(0).numpy()
            obs, _, term, trunc, info = env.step(act, on_frame=_cap)
            max_drift = max(max_drift, float(info.get("paper_drift_mm", 0.0)))
            max_wtau = max(max_wtau, float(info.get("waist_torque_nm", 0.0)))
            _fl = float(np.hypot(*(env.sim.data.xpos[_lf_id][:2] - _lf0[:2])) * 1000.0)
            _fr = float(np.hypot(*(env.sim.data.xpos[_rf_id][:2] - _rf0[:2])) * 1000.0)
            max_foot_draw = max(max_foot_draw, _fl, _fr)
            if term or trunc:
                break

        m = env.sim.canvas.compute_metrics()
        # Save clean comparison PNG (Target | Actual Physical Ink | Diff Overlay)
        comp_png = out_dir / f"{name}_{tag}_ink_compare.png"
        cv2.imwrite(str(comp_png), cv2.cvtColor(env.sim.canvas.make_comparison_image(), cv2.COLOR_RGB2BGR))

        erased_frac = 0.0
        swapped_ok = False
        if do_erase and not env.sim.is_fallen():
            rem = erase_whiteboard_region(env.sim, env.ik, on_step=lambda: _cap(env.sim))
            erased_frac = 1.0 - rem
        if do_swap and not env.sim.is_fallen():
            swapped_ok = replace_paper_sheet(env.sim, env.ik, on_step=lambda: _cap(env.sim))
        foot_after = max(
            float(np.hypot(*(env.sim.data.xpos[_lf_id][:2] - _lf0[:2])) * 1000.0),
            float(np.hypot(*(env.sim.data.xpos[_rf_id][:2] - _rf0[:2])) * 1000.0),
        )

        mp4_path = vid_dir / f"{name}_{tag}.mp4"
        if frames:
            imageio.mimsave(str(mp4_path), frames, fps=20, macro_block_size=1)
            all_frames.extend(frames)

        summary[name] = {
            "grasp_style": tool.grasp_style,
            "diameter_mm": round(tool.diameter_mm, 1),
            "surface_z_cm": round(surf.center[2] * 100.0, 1),
            "chamfer_mm": round(m.chamfer_mm, 2),
            "recall_1_5mm": round(m.target_recall_1_5mm, 3),
            "precision_1_5mm": round(m.ink_precision_1_5mm, 3),
            "recall_3mm": round(m.target_recall_3mm, 3),
            "iou": round(m.iou, 3),
            "stroke_continuity": round(m.stroke_continuity, 3),
            "mid_stroke_drops": int(m.mid_stroke_drops),
            "dot_fragmentation": round(m.dot_fragmentation, 2),
            "smudge_ratio": round(m.smudge_ratio, 4),
            "max_paper_drift_mm": round(max_drift, 2),
            "max_foot_draw_mm": round(max_foot_draw, 1),
            "foot_after_action_mm": round(foot_after, 1),
            "max_waist_tau_nm": round(max_wtau, 1),
            "erased_frac": round(erased_frac, 3),
            "swapped_ok": swapped_ok,
            "fallen": bool(env.sim.is_fallen()),
        }
        print(f"[EVAL {name}] {json.dumps(summary[name])}", flush=True)

    if all_frames:
        reel_path = vid_dir / f"SHOWCASE_draw_v4_{tag}.mp4"
        imageio.mimsave(str(reel_path), all_frames, fps=20, macro_block_size=1)
        # Build 3x3 contact sheet
        idxs = np.linspace(0, len(all_frames) - 1, 9).astype(int)
        tiles = [cv2.resize(all_frames[i], (426, 320)) for i in idxs]
        sheet = np.vstack([np.hstack(tiles[0:3]), np.hstack(tiles[3:6]), np.hstack(tiles[6:9])])
        cv2.imwrite(str(vid_dir / f"SHOWCASE_draw_v4_{tag}_sheet.jpg"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 90])

    env.close()
    return summary


def _run_val_episode(args_tuple: Tuple[int, Dict[str, Any], Optional[Dict[str, Any]], Optional[Dict[str, Any]]]) -> Dict[str, float]:
    """Run one independent held-out DR validation episode (separate fixed corpus seed, never seen in train)."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    idx, cfg_dict, policy_sd, rms_sd = args_tuple
    # Fixed diverse unseen validation configs (4 surfaces x 3 grasp classes, full DR ON!)
    val_specs = [
        (SurfaceConfig(kind="flat_whiteboard", width=0.28, height=0.19, center=(0.34, -0.05, 0.60), tilt_from_vertical_rad=1.50, yaw_rad=0.07), _make_tool_with_diam("dry_erase", 17.5), 9101),
        (SurfaceConfig(kind="whiteboard", width=0.36, height=0.24, center=(0.41, -0.05, 1.00), tilt_from_vertical_rad=0.06, yaw_rad=-0.10), _make_tool_with_diam("dry_erase", 11.4), 9202),
        (SurfaceConfig(kind="paper_desk", width=0.26, height=0.19, center=(0.35, -0.05, 0.74), tilt_from_vertical_rad=1.55, yaw_rad=0.04, desk_friction_mu=0.18), _make_tool_with_diam("pencil", 7.4), 9303),
        (SurfaceConfig(kind="whiteboard", width=0.34, height=0.23, center=(0.39, -0.05, 0.88), tilt_from_vertical_rad=0.36, yaw_rad=0.09), _make_tool_with_diam("dry_erase", 15.2), 9404),
    ]
    surf, tl, vseed = val_specs[idx % len(val_specs)]
    vcfg = DrawV4Config(**{**cfg_dict, "domain_randomize": True, "visual_servo_prob": 1.0, "max_steps": 4500})
    env = G1ZeroDotDrawEnv(cfg=vcfg, seed=vseed)
    obs, _ = env.reset(seed=vseed, surface=surf, tool=tl)
    pol = None
    rms = None
    if policy_sd is not None and rms_sd is not None:
        pol = DrawActorCritic(env.obs_dim, env.act_dim, hidden=256)
        pol.load_state_dict(policy_sd)
        pol.eval()
        rms = RunningMeanStd(env.obs_dim)
        rms.load_state_dict(rms_sd)
    info: Dict[str, Any] = {}
    for _ in range(vcfg.max_steps):
        if pol is not None and rms is not None:
            with torch.no_grad():
                act = pol.act_deterministic(torch.from_numpy(rms.normalize(obs)).unsqueeze(0)).squeeze(0).numpy()
        else:
            act = np.zeros(env.act_dim, dtype=np.float32)
        obs, _, term, trunc, info = env.step(act)
        if term or trunc:
            break
    m = env.sim.canvas.compute_metrics()
    out = {
        "chamfer_mm": float(m.chamfer_mm),
        "recall_1_5mm": float(m.target_recall_1_5mm),
        "precision_1_5mm": float(m.ink_precision_1_5mm),
        "continuity": float(m.stroke_continuity),
        "smudge": float(m.smudge_ratio),
        "max_foot_mm": float(info.get("max_foot_move_mm", 0.0)),
        "paper_drift_mm": float(info.get("paper_drift_mm", 0.0)),
        "fallen": float(1.0 if env.sim.is_fallen() else 0.0),
        "finished": float(info.get("finished", 0.0)),
    }
    env.close()
    return out


def evaluate_heldout_validation(
    policy: Optional[DrawActorCritic],
    obs_rms: Optional[RunningMeanStd],
    cfg_dict: Dict[str, Any],
) -> Tuple[float, Dict[str, float]]:
    """Evaluate 4 independent unseen DR validation tasks in parallel -> unbiased best.pt selection!"""
    ctx = mp.get_context("spawn")
    p_sd = {k: v.detach().cpu() for k, v in policy.state_dict().items()} if policy is not None else None
    r_sd = obs_rms.state_dict() if obs_rms is not None else None
    jobs = [(i, cfg_dict, p_sd, r_sd) for i in range(4)]
    with ctx.Pool(processes=4) as pool:
        rows = pool.map(_run_val_episode, jobs)
    agg = {k: float(np.mean([r[k] for r in rows])) for k in rows[0].keys()}
    # Composite held-out score: rewards recall+precision+continuity+finish, penalizes chamfer/smudge/foot/falls
    score = (
        80.0 * agg["recall_1_5mm"]
        + 60.0 * agg["precision_1_5mm"]
        + 50.0 * agg["continuity"]
        + 40.0 * agg["finished"]
        - 18.0 * agg["chamfer_mm"]
        - 80.0 * agg["smudge"]
        - 0.60 * agg["max_foot_mm"]
        - 6.0 * agg["paper_drift_mm"]
        - 200.0 * agg["fallen"]
    )
    return float(score), agg


def main() -> None:
    ap = argparse.ArgumentParser(description="Train G1 Burn The Chat v6 Free-Base Zero-Dot Residual RL")
    ap.add_argument("--out-dir", default="outputs/rl_draw_v6")
    ap.add_argument("--wbc-ckpt", default=str(default_wbc_ckpt_path() or ""))
    ap.add_argument("--fix-pelvis-base", action="store_true")
    ap.add_argument("--n-envs", type=int, default=44)
    ap.add_argument("--rollout-steps", type=int, default=160)
    ap.add_argument("--updates", type=int, default=90)
    ap.add_argument("--val-every", type=int, default=12)
    ap.add_argument("--lr", type=float, default=2.2e-4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument("--skip-showcase", action="store_true")
    args = ap.parse_args()

    if torch.cuda.is_available():
        if "LANDLORD_VRAM_FRAC" in os.environ:
            torch.cuda.set_per_process_memory_fraction(float(os.environ["LANDLORD_VRAM_FRAC"]))
        elif "LANDLORD_VRAM_GB" in os.environ:
            tot = torch.cuda.get_device_properties(0).total_memory / 2**30
            frac = min(0.95, float(os.environ["LANDLORD_VRAM_GB"]) / tot)
            torch.cuda.set_per_process_memory_fraction(frac)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Exact train/eval parity on compact residual bounds & full DR! (512x384 canvas keeps 44-worker rollouts 3x faster;
    # policy observations are 100% resolution-independent metric coordinates!)
    cfg_dict = dict(
        fix_pelvis_base=bool(args.fix_pelvis_base),
        wbc_ckpt_path=args.wbc_ckpt if args.wbc_ckpt else None,
        canvas_res=(512, 384),
        domain_randomize=True,
        auto_calibrate_plane=True,
        visual_servo_prob=0.92,
        max_steps=3200,
    )
    # Measure exact zero-residual classical baseline on the 4-task held-out DR validation suite BEFORE RL!
    base_val_score, base_val = evaluate_heldout_validation(None, None, cfg_dict)
    print(
        f"VAL_BASELINE (zero-residual): score={base_val_score:6.1f} | "
        f"chamf={base_val['chamfer_mm']:.2f}mm rec1.5={base_val['recall_1_5mm']*100:.1f}% "
        f"prec1.5={base_val['precision_1_5mm']*100:.1f}% cont={base_val['continuity']*100:.1f}% "
        f"smg={base_val['smudge']*100:.2f}% foot={base_val['max_foot_mm']:.1f}mm fell={base_val['fallen']*100:.0f}%",
        flush=True,
    )

    vec = SubprocVecEnv(args.n_envs, cfg_dict, seed=args.seed)
    obs = vec.reset()
    obs_dim = int(obs.shape[1])
    act_dim = G1ZeroDotDrawEnv.ACT_DIM

    obs_rms = RunningMeanStd(obs_dim)
    obs_rms.update(obs)
    policy = DrawActorCritic(obs_dim, act_dim, hidden=256).to(dev)
    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=1e-4)

    T = args.rollout_steps
    N = args.n_envs
    GAMMA, LAM, CLIP = 0.99, 0.95, 0.18
    best_val_score = -1e9
    history: List[Dict[str, Any]] = []
    val_history: List[Dict[str, Any]] = [{"upd": 0, "tag": "classical_baseline", "score": round(base_val_score, 2), **base_val}]
    t0 = time.time()

    print(f"=== G1_DRAW_V6 RESIDUAL RL TRAINING START (N={N}, T={T}, updates={args.updates}, dev={dev}) ===", flush=True)

    for upd in range(1, args.updates + 1):
        b_obs = np.empty((T, N, obs_dim), dtype=np.float32)
        b_u = np.empty((T, N, act_dim), dtype=np.float32)
        b_lp = np.empty((T, N), dtype=np.float32)
        b_rew = np.empty((T, N), dtype=np.float32)
        b_done = np.empty((T, N), dtype=np.float32)
        b_val = np.empty((T, N), dtype=np.float32)
        ep_infos: List[Dict[str, Any]] = []

        policy.eval()
        for t in range(T):
            obs_rms.update(obs)
            obs_n = obs_rms.normalize(obs)
            b_obs[t] = obs_n
            with torch.no_grad():
                ot = torch.from_numpy(obs_n).to(dev)
                act_t, u_t, lp_t, val = policy.sample_and_logprob(ot)
            act_np = act_t.cpu().numpy()
            b_u[t] = u_t.cpu().numpy()
            b_lp[t] = lp_t.cpu().numpy()
            b_val[t] = val.cpu().numpy()

            obs, rews, terms, truncs, final_obs_list, infos = vec.step(act_np)
            # Exact finite-horizon truncation bootstrapping (preserve V(final_obs) on timeout, zero ONLY on terminal!)
            rews_eff = rews.copy()
            trunc_idxs = [i for i, fo in enumerate(final_obs_list) if fo is not None]
            if trunc_idxs:
                f_batch = np.stack([obs_rms.normalize(final_obs_list[i]) for i in trunc_idxs], axis=0)
                with torch.no_grad():
                    v_trunc = policy(torch.from_numpy(f_batch).to(dev))[2].cpu().numpy()
                for idx_i, vt in zip(trunc_idxs, v_trunc):
                    rews_eff[idx_i] += GAMMA * float(vt)
            b_rew[t] = rews_eff
            b_done[t] = np.clip(terms + truncs, 0.0, 1.0)
            for inf in infos:
                if "terminal_info" in inf:
                    ep_infos.append(inf["terminal_info"])

        with torch.no_grad():
            last_v = policy(torch.from_numpy(obs_rms.normalize(obs)).to(dev))[2].cpu().numpy()

        adv = np.zeros_like(b_rew)
        gae = np.zeros(N, dtype=np.float32)
        for t in reversed(range(T)):
            nxt = last_v if t == T - 1 else b_val[t + 1]
            not_done = 1.0 - b_done[t]
            gae = (b_rew[t] + GAMMA * nxt * not_done - b_val[t]) + GAMMA * LAM * not_done * gae
            adv[t] = gae
        ret = adv + b_val
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        # PPO update on GPU (exact TanhNormal log-prob + KL early stopping!)
        policy.train()
        fo = torch.from_numpy(b_obs.reshape(-1, obs_dim)).to(dev)
        fu = torch.from_numpy(b_u.reshape(-1, act_dim)).to(dev)
        flp = torch.from_numpy(b_lp.reshape(-1)).to(dev)
        fadv = torch.from_numpy(adv.reshape(-1)).to(dev)
        fret = torch.from_numpy(ret.reshape(-1)).to(dev)
        M = len(fo)
        mb = max(256, M // 8)
        lr_now = args.lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * upd / args.updates)))
        for g in opt.param_groups:
            g["lr"] = lr_now

        for _ in range(4):
            perm = torch.randperm(M, device=dev)
            kl_sum = 0.0
            n_mb = 0
            for s0 in range(0, M, mb):
                idx = perm[s0 : s0 + mb]
                lp_new, ent, val = policy.evaluate_latent(fo[idx], fu[idx])
                log_r = (lp_new - flp[idx]).clamp(-8.0, 8.0)
                ratio = log_r.exp()
                surr = -torch.minimum(ratio * fadv[idx], ratio.clamp(1.0 - CLIP, 1.0 + CLIP) * fadv[idx]).mean()
                vloss = 0.5 * (val - fret[idx]).square().mean()
                loss = surr + 0.5 * vloss - 0.0015 * ent.mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 0.6)
                opt.step()
                kl_sum += float(((ratio - 1.0) - log_r).mean().item())
                n_mb += 1
            if n_mb > 0 and (kl_sum / n_mb) > 0.03:
                break

        # Log rolling training metrics (NEVER fabricate 0.0 chamfer when key missing!)
        mins = (time.time() - t0) / 60.0
        payload = {
            "policy": policy.state_dict(),
            "obs_rms": obs_rms.state_dict(),
            "obs_dim": obs_dim,
            "act_dim": act_dim,
            "upd": upd,
            "cfg": cfg_dict,
        }
        if ep_infos:
            def _mf(k: str, default: float = float("nan")) -> float:
                vals = [float(e[k]) for e in ep_infos if k in e]
                return float(np.mean(vals)) if vals else default
            chamf = _mf("chamfer_mm", 99.0)
            cont = _mf("stroke_continuity", 0.0)
            rec15 = _mf("recall_1_5mm", 0.0)
            drops = _mf("mid_stroke_drops", 0.0)
            drift = _mf("paper_drift_mm", 0.0)
            smudge = _mf("smudge_ratio", 0.0)
            fmove = _mf("max_foot_move_mm", 0.0)
            fell = _mf("fallen", 0.0)
            ep_ret = _mf("ep_return", 0.0)
            row = {
                "upd": upd, "steps": upd * T * N, "mins": round(mins, 1), "n_ep": len(ep_infos),
                "ret": round(ep_ret, 1), "chamfer_mm": round(chamf, 2),
                "recall_1_5mm": round(rec15, 3), "continuity": round(cont, 3),
                "drops": round(drops, 2), "smudge": round(smudge, 4),
                "max_foot_mm": round(fmove, 1), "paper_drift_mm": round(drift, 2), "fell": round(fell, 3),
            }
            history.append(row)
            payload["metrics"] = row
            print(
                f"DRAW_V6 upd {upd:3d}/{args.updates} ({upd*T*N//1000:4d}k) {mins:4.1f}m [n={len(ep_infos):2d}] | "
                f"ret={ep_ret:6.1f} chamf={chamf:4.2f}mm rec1.5={rec15*100:4.1f}% "
                f"cont={cont*100:4.1f}% smg={smudge*100:4.2f}% foot={fmove:4.1f}mm fell={fell*100:3.0f}%",
                flush=True,
            )
        torch.save(payload, out_dir / "latest.pt")

        # Independent held-out DR validation for unbiased best.pt selection!
        if (upd % args.val_every == 0) or (upd == args.updates):
            v_score, v_agg = evaluate_heldout_validation(policy, obs_rms, cfg_dict)
            v_row = {"upd": upd, "mins": round(mins, 1), "score": round(v_score, 2), **v_agg}
            val_history.append(v_row)
            delta_base = v_score - base_val_score
            is_best = v_score > best_val_score
            print(
                f"  >> VAL_HELDOUT upd {upd:3d}: score={v_score:6.1f} (vs base {delta_base:+5.1f}) | "
                f"chamf={v_agg['chamfer_mm']:.2f}mm rec1.5={v_agg['recall_1_5mm']*100:.1f}% "
                f"prec1.5={v_agg['precision_1_5mm']*100:.1f}% cont={v_agg['continuity']*100:.1f}% "
                f"smg={v_agg['smudge']*100:.2f}% foot={v_agg['max_foot_mm']:.1f}mm fell={v_agg['fallen']*100:.0f}%"
                f"{'  *** NEW BEST ***' if is_best else ''}",
                flush=True,
            )
            if is_best:
                best_val_score = v_score
                payload["val_metrics"] = v_row
                torch.save(payload, out_dir / "best.pt")

    vec.close()
    (out_dir / "metrics_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (out_dir / "val_history.json").write_text(json.dumps(val_history, indent=2), encoding="utf-8")

    if not args.skip_showcase:
        best_p = out_dir / "best.pt" if (out_dir / "best.pt").exists() else out_dir / "latest.pt"
        ck = torch.load(str(best_p), map_location="cpu", weights_only=False)
        policy_cpu = DrawActorCritic(obs_dim, act_dim, hidden=256)
        policy_cpu.load_state_dict(ck["policy"])
        obs_rms.load_state_dict(ck["obs_rms"])
        summary = evaluate_and_render_showcase(
            policy_cpu, obs_rms, out_dir, args.wbc_ckpt if args.wbc_ckpt else None, bool(args.fix_pelvis_base), tag="final"
        )
        (out_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"=== G1_DRAW_V6_DONE -> {out_dir} (best_val={best_val_score:.2f} vs base={base_val_score:.2f}) ===", flush=True)


if __name__ == "__main__":
    main()
