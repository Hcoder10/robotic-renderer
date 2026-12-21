#!/usr/bin/env python3
"""40-Worker Parallel Free-Base Multi-Grasp Any-Size Marker/Pen/Pencil Pickup PPO Trainer (v3, Req B & D).

Trains ONE unified policy that automatically adapts across ALL 3 diameter-matched BrainCo Revo 2 grasps:
  - Class 0 (`power_fist`, 14..22 mm thick/jumbo Expo): full 4-finger wrap + thumb lock -> vertical fist grip!
  - Class 1 (`lateral_pinch`, 10..14 mm slim dry-erase): opposed thumb vs index+middle power pinch!
  - Class 2 (`precision_tripod`, 6.5..10 mm pen / #2 pencil): ring & pinky pre-tucked clear of tabletop -> 3-finger scoop!

Runs genuine FREE-BASE 29-DOF G1 (`fix_pelvis_base=False` driven live by `g1_draw_wbc_v1.pt`), squatting down
on its own two feet to ANY table height (`48..96 cm`), and renders a 3-class close-up showcase MP4 + sheet!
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

from g1_draw.control.wbc_balance import G1DrawWBCController, default_wbc_ckpt_path
from g1_draw.rl.pickup_multigrasp_env import (
    G1MultiGraspPickupEnv,
    MultiGraspMarkerSpec,
    MultiGraspPickupConfig,
)
from g1_draw.sim.configs import select_grasp_for_diameter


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
        m2 = self.var * self.count + b_var * b_cnt + (delta ** 2) * (self.count * b_cnt / tot)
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


class PickupActorCritic(nn.Module):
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
        nn.init.orthogonal_(self.actor_net[-1].weight, gain=0.05)
        nn.init.zeros_(self.actor_net[-1].bias)
        self.log_std = nn.Parameter(torch.full((act_dim,), math.log(0.28)))

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu = torch.tanh(self.actor_net(obs))
        std = self.log_std.exp().clamp(0.05, 0.55)
        val = self.critic_net(obs).squeeze(-1)
        return mu, std, val

    @torch.no_grad()
    def act_deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.actor_net(obs))


def _worker_loop(conn, cfg_dict: Dict[str, Any], seed: int) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    cfg = MultiGraspPickupConfig(**cfg_dict)
    env = G1MultiGraspPickupEnv(cfg=cfg, seed=seed)
    while True:
        cmd, data = conn.recv()
        if cmd == "reset":
            obs, info = env.reset()
            conn.send((obs, info))
        elif cmd == "step":
            obs, rew, term, trunc, info = env.step(data)
            done = bool(term or trunc)
            if done:
                term_info = dict(info)
                obs, _ = env.reset()
                info = {"terminal_info": term_info}
            conn.send((obs, rew, done, info))
        elif cmd == "close":
            env.close()
            conn.close()
            break


class SubprocPickupVecEnv:
    def __init__(self, n_envs: int, cfg_dict: Dict[str, Any], seed: int = 200) -> None:
        self.n_envs = n_envs
        ctx = mp.get_context("spawn")
        self.conns = []
        self.procs = []
        for i in range(n_envs):
            p_conn, c_conn = ctx.Pipe()
            p = ctx.Process(target=_worker_loop, args=(c_conn, cfg_dict, seed + i * 89), daemon=True)
            p.start()
            c_conn.close()
            self.conns.append(p_conn)
            self.procs.append(p)

    def reset(self) -> np.ndarray:
        for c in self.conns:
            c.send(("reset", None))
        return np.stack([c.recv()[0] for c in self.conns], axis=0)

    def step(self, actions: np.ndarray):
        for c, a in zip(self.conns, actions):
            c.send(("step", a))
        res = [c.recv() for c in self.conns]
        return (
            np.stack([r[0] for r in res], axis=0),
            np.array([r[1] for r in res], dtype=np.float32),
            np.array([r[2] for r in res], dtype=np.float32),
            [r[3] for r in res],
        )

    def close(self) -> None:
        for c in self.conns:
            try:
                c.send(("close", None))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=3.0)


def evaluate_and_render_pickup_showcase(
    policy: PickupActorCritic,
    obs_rms: RunningMeanStd,
    out_dir: Path,
    wbc_ckpt: Optional[str],
    fix_pelvis_base: bool,
    tag: str = "final",
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    wbc = None if fix_pelvis_base else G1DrawWBCController(ckpt_path=Path(wbc_ckpt) if wbc_ckpt else None, device="cpu")
    cfg = MultiGraspPickupConfig(fix_pelvis_base=fix_pelvis_base, wbc_ckpt_path=wbc_ckpt, domain_randomize=False)
    env = G1MultiGraspPickupEnv(cfg=cfg, seed=888, wbc_controller=wbc)
    policy.eval()

    cases = [
        ("jumbo_expo_19mm_powerfist_lowtable", MultiGraspMarkerSpec(barrel_radius=0.0095, length=0.140, mass=0.024, rgba=(0.96, 0.97, 0.99, 1.0), cap_rgba=(0.10, 0.24, 0.70, 1.0), grasp_style="power_fist"), 0.56, (0.31, -0.07), 0.15),
        ("slim_marker_11_8mm_latpinch_desk", MultiGraspMarkerSpec(barrel_radius=0.0059, length=0.132, mass=0.014, rgba=(0.95, 0.96, 0.98, 1.0), cap_rgba=(0.12, 0.56, 0.34, 1.0), grasp_style="lateral_pinch"), 0.74, (0.32, -0.06), -0.22),
        ("pencil_7_4mm_tripod_desk", MultiGraspMarkerSpec(barrel_radius=0.0037, length=0.160, mass=0.008, rgba=(0.95, 0.78, 0.18, 1.0), cap_rgba=(0.90, 0.50, 0.56, 1.0), grasp_style="precision_tripod"), 0.72, (0.31, -0.08), 0.10),
    ]

    summary: Dict[str, Any] = {}
    all_frames: List[np.ndarray] = []

    for name, mk, tz, mxy, myaw in cases:
        obs, _ = env.reset(seed=888, marker=mk, table_z=tz, marker_xy=mxy, marker_yaw=myaw)
        frames: List[np.ndarray] = []

        def _cap(e_obj):
            main = e_obj.render("observer_cam", width=480, height=360)
            cu = e_obj.render("closeup_cam", width=480, height=360)
            side = np.hstack([main, cu])
            ph_names = ("APPROACH", "GRASP", "LIFT+ORIENT", "PLACE")
            ph, _ = e_obj._phase_and_frac(e_obj._step_i)
            hdr = f"{name} | {mk.grasp_style} ({mk.diameter_mm:.1f}mm) | table={tz*100:.0f}cm | {ph_names[ph]}"
            cv2.rectangle(side, (0, 0), (960, 28), (18, 22, 30), -1)
            cv2.putText(side, hdr, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (110, 235, 255), 1, cv2.LINE_AA)
            frames.append(side)

        last_info: Dict[str, Any] = {}
        for _ in range(env._total_steps() + 2):
            with torch.no_grad():
                ot = torch.from_numpy(obs_rms.normalize(obs)).unsqueeze(0)
                act = policy.act_deterministic(ot).squeeze(0).numpy()
            obs, _, term, trunc, last_info = env.step(act, on_frame=_cap)
            if term or trunc:
                break

        all_frames.extend(frames)
        summary[name] = {
            "grasp_style": mk.grasp_style,
            "diameter_mm": round(mk.diameter_mm, 1),
            "table_z_cm": round(tz * 100.0, 1),
            "lifted_ok": bool(last_info.get("lifted_ok", 0.0) > 0.5),
            "placed_ok": bool(last_info.get("placed_ok", 0.0) > 0.5),
            "max_lift_mm": round(float(last_info.get("max_lift_mm", 0.0)), 1),
            "dist_place_mm": round(float(last_info.get("dist_place_mm", 0.0)), 1),
            "fallen": bool(last_info.get("fallen", 0.0) > 0.5),
        }
        print(f"[PICKUP EVAL {name}] {json.dumps(summary[name])}", flush=True)

    if all_frames:
        mp4_path = out_dir / f"DEMO_multigrasp_pickup_{tag}.mp4"
        imageio.mimsave(str(mp4_path), all_frames, fps=20, macro_block_size=1)
        idxs = np.linspace(0, len(all_frames) - 1, 9).astype(int)
        tiles = [cv2.resize(all_frames[i], (480, 180)) for i in idxs]
        sheet = np.vstack([np.hstack(tiles[0:3]), np.hstack(tiles[3:6]), np.hstack(tiles[6:9])])
        cv2.imwrite(str(out_dir / f"DEMO_multigrasp_pickup_{tag}_sheet.jpg"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 90])

    env.close()
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Train G1 Burn The Chat v3 Multi-Grasp Free-Base Marker Pickup RL")
    ap.add_argument("--out-dir", default="outputs/rl_pickup_v3")
    ap.add_argument("--wbc-ckpt", default=str(default_wbc_ckpt_path() or ""))
    ap.add_argument("--fix-pelvis-base", action="store_true")
    ap.add_argument("--n-envs", type=int, default=40)
    ap.add_argument("--rollout-steps", type=int, default=120)
    ap.add_argument("--updates", type=int, default=95)
    ap.add_argument("--lr", type=float, default=3.2e-4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=20261221)
    args = ap.parse_args()

    if "LANDLORD_VRAM_GB" in os.environ and torch.cuda.is_available():
        tot = torch.cuda.get_device_properties(0).total_memory / 2**30
        frac = min(0.95, float(os.environ["LANDLORD_VRAM_GB"]) / tot)
        torch.cuda.set_per_process_memory_fraction(frac)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    cfg_dict = dict(
        fix_pelvis_base=bool(args.fix_pelvis_base),
        wbc_ckpt_path=args.wbc_ckpt if args.wbc_ckpt else None,
        domain_randomize=True,
    )
    vec = SubprocPickupVecEnv(args.n_envs, cfg_dict, seed=args.seed)
    obs = vec.reset()
    obs_dim = int(obs.shape[1])
    act_dim = G1MultiGraspPickupEnv.ACT_DIM

    obs_rms = RunningMeanStd(obs_dim)
    obs_rms.update(obs)
    policy = PickupActorCritic(obs_dim, act_dim, hidden=256).to(dev)
    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=1e-4)

    T = args.rollout_steps
    N = args.n_envs
    GAMMA, LAM, CLIP = 0.99, 0.95, 0.20
    best_score = -1e9
    history: List[Dict[str, Any]] = []
    t0 = time.time()

    print(f"=== G1_PICKUP_V3 MULTI-GRASP FREE-BASE TRAINING START (N={N}, T={T}, updates={args.updates}) ===", flush=True)

    for upd in range(1, args.updates + 1):
        b_obs = np.empty((T, N, obs_dim), dtype=np.float32)
        b_act = np.empty((T, N, act_dim), dtype=np.float32)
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
                mu, std, val = policy(ot)
                dist = torch.distributions.Normal(mu, std)
                act_t = dist.sample().clamp(-1.0, 1.0)
                lp_t = dist.log_prob(act_t).sum(-1)
            act_np = act_t.cpu().numpy()
            b_act[t] = act_np
            b_lp[t] = lp_t.cpu().numpy()
            b_val[t] = val.cpu().numpy()
            obs, rews, dones, infos = vec.step(act_np)
            b_rew[t] = rews
            b_done[t] = dones
            for inf in infos:
                if "terminal_info" in inf:
                    ep_infos.append(inf["terminal_info"])

        with torch.no_grad():
            last_v = policy(torch.from_numpy(obs_rms.normalize(obs)).to(dev))[2].cpu().numpy()

        adv = np.zeros_like(b_rew)
        gae = np.zeros(N, dtype=np.float32)
        for t in reversed(range(T)):
            nxt = last_v if t == T - 1 else b_val[t + 1]
            gae = (b_rew[t] + GAMMA * nxt * (1.0 - b_done[t]) - b_val[t]) + GAMMA * LAM * (1.0 - b_done[t]) * gae
            adv[t] = gae
        ret = adv + b_val
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        policy.train()
        fo = torch.from_numpy(b_obs.reshape(-1, obs_dim)).to(dev)
        fa = torch.from_numpy(b_act.reshape(-1, act_dim)).to(dev)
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
            for s0 in range(0, M, mb):
                idx = perm[s0 : s0 + mb]
                mu, std, val = policy(fo[idx])
                dist = torch.distributions.Normal(mu, std)
                lp_new = dist.log_prob(fa[idx]).sum(-1)
                ratio = (lp_new - flp[idx]).clamp(-8.0, 8.0).exp()
                surr = -torch.minimum(ratio * fadv[idx], ratio.clamp(1.0 - CLIP, 1.0 + CLIP) * fadv[idx]).mean()
                vloss = 0.5 * (val - fret[idx]).square().mean()
                ent = dist.entropy().sum(-1).mean()
                loss = surr + 0.5 * vloss - 0.002 * ent
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 0.7)
                opt.step()

        if ep_infos:
            mf = lambda k: float(np.mean([e[k] for e in ep_infos if k in e]))
            by_cls = {}
            for gs in ("power_fist", "lateral_pinch", "precision_tripod"):
                sub = [e["lifted_ok"] for e in ep_infos if e.get("grasp_style") == gs]
                by_cls[gs] = float(np.mean(sub)) if sub else 0.0
            lift = mf("lifted_ok")
            place = mf("placed_ok")
            fell = mf("fallen")
            ep_ret = mf("ep_return")
            mins = (time.time() - t0) / 60.0
            row = {
                "upd": upd, "steps": upd * T * N, "mins": round(mins, 1),
                "ret": round(ep_ret, 1), "lift": round(lift, 3), "place": round(place, 3),
                "lift_fist": round(by_cls["power_fist"], 3),
                "lift_pinch": round(by_cls["lateral_pinch"], 3),
                "lift_tripod": round(by_cls["precision_tripod"], 3),
                "fell": round(fell, 3),
            }
            history.append(row)
            print(
                f"PICKUP_V3 upd {upd:3d}/{args.updates} ({upd*T*N//1000:4d}k) {mins:4.1f}m | "
                f"ret={ep_ret:6.1f} LIFT={lift*100:4.1f}% [fist={by_cls['power_fist']*100:4.0f}% pinch={by_cls['lateral_pinch']*100:4.0f}% tri={by_cls['precision_tripod']*100:4.0f}%] "
                f"PLACE={place*100:4.1f}% fell={fell*100:3.0f}%",
                flush=True,
            )
            score = 100.0 * lift + 80.0 * place - 80.0 * fell
            payload = {
                "policy": policy.state_dict(),
                "obs_rms": obs_rms.state_dict(),
                "obs_dim": obs_dim,
                "act_dim": act_dim,
                "upd": upd,
                "cfg": cfg_dict,
                "metrics": row,
            }
            torch.save(payload, out_dir / "latest.pt")
            if score > best_score and upd >= 5:
                best_score = score
                torch.save(payload, out_dir / "best.pt")

    vec.close()
    (out_dir / "metrics_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    best_p = out_dir / "best.pt" if (out_dir / "best.pt").exists() else out_dir / "latest.pt"
    ck = torch.load(str(best_p), map_location="cpu", weights_only=False)
    policy_cpu = PickupActorCritic(obs_dim, act_dim, hidden=256)
    policy_cpu.load_state_dict(ck["policy"])
    obs_rms.load_state_dict(ck["obs_rms"])
    summary = evaluate_and_render_pickup_showcase(
        policy_cpu, obs_rms, out_dir, args.wbc_ckpt if args.wbc_ckpt else None, bool(args.fix_pelvis_base), tag="final"
    )
    (out_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"=== G1_PICKUP_V3_DONE -> {out_dir} ===", flush=True)


if __name__ == "__main__":
    main()
