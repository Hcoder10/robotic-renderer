#!/usr/bin/env python3
"""Multi-core Vectorized PPO Trainer for Unitree G1 + BrainCo Revo 2 Any-Size Marker Pick-Up & Place.

Trains a single sim2real residual policy across marker diameters 9.6 mm (thin Expo/pencil) through 19.6 mm
(jumbo Expo), randomized table heights (68-82 cm), positions, yaws (+-43 deg), friction, PD mismatch,
DDS latency, and noisy camera estimates, then records crisp H.264 showcase MP4s!
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2
import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from g1_draw.rl.pickup_env import G1MarkerPickPlaceEnv, MarkerSpec, PickupRLConfig
from g1_draw.rl.ppo_trainer import ResidualActorCritic, RunningMeanStd


class ThreadedPickupVecEnv:
    """GIL-releasing parallel MuJoCo pickup env pool (zero pagefile bloat on Windows)."""

    def __init__(self, cfg: PickupRLConfig, num_envs: int = 8, base_seed: int = 42) -> None:
        self.num_envs = num_envs
        self.envs = [G1MarkerPickPlaceEnv(cfg=cfg, seed=base_seed + 101 * i) for i in range(num_envs)]
        self.obs_dim = self.envs[0].obs_dim
        self.act_dim = self.envs[0].act_dim
        self._pool = ThreadPoolExecutor(max_workers=num_envs)

    def reset(self) -> np.ndarray:
        obs_list = list(self._pool.map(lambda e: e.reset()[0], self.envs))
        return np.stack(obs_list, axis=0)

    def step(self, actions: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Dict]]:
        def _one(args):
            env, act = args
            obs, rew, term, trunc, info = env.step(act)
            done = term or trunc
            if done:
                info = dict(info)
                info["ep_summary"] = {
                    "ep_return": float(info["ep_return"]),
                    "lifted_ok": float(info["lifted_ok"]),
                    "placed_ok": float(info["placed_ok"]),
                    "max_lift_mm": float(info["max_lift_mm"]),
                    "dist_place_mm": float(info["dist_place_mm"]),
                    "diameter_mm": float(info["diameter_mm"]),
                }
                obs, _ = env.reset()
            return obs, rew, float(done), info

        out = list(self._pool.map(_one, zip(self.envs, actions)))
        obs_b = np.stack([x[0] for x in out], axis=0)
        rew_b = np.array([x[1] for x in out], dtype=np.float32)
        done_b = np.array([x[2] for x in out], dtype=np.float32)
        infos = [x[3] for x in out]
        return obs_b, rew_b, done_b, infos

    def close(self) -> None:
        for e in self.envs:
            e.close()
        self._pool.shutdown(wait=True)


def make_pickup_benchmarks():
    """6 held-out multi-size marker pick-and-place benchmarks (10mm slim -> 18.4mm jumbo, angled & shifted!)."""
    return [
        ("slim_10_4mm", MarkerSpec(barrel_radius=0.0052, length=0.136, mass=0.013, cap_rgba=(0.10, 0.24, 0.62, 1.0)), 0.75, (0.31, -0.06), 0.08, (0.33, -0.13)),
        ("thin_11_6mm_yaw", MarkerSpec(barrel_radius=0.0058, length=0.140, mass=0.015, cap_rgba=(0.15, 0.35, 0.78, 1.0)), 0.72, (0.33, -0.08), -0.32, (0.31, -0.02)),
        ("std_14_0mm", MarkerSpec(barrel_radius=0.0070, length=0.142, mass=0.020, cap_rgba=(0.12, 0.56, 0.32, 1.0)), 0.76, (0.30, -0.05), 0.25, (0.34, -0.12)),
        ("thick_16_4mm", MarkerSpec(barrel_radius=0.0082, length=0.144, mass=0.024, cap_rgba=(0.76, 0.42, 0.12, 1.0)), 0.78, (0.34, -0.09), -0.20, (0.30, -0.03)),
        ("jumbo_18_4mm", MarkerSpec(barrel_radius=0.0092, length=0.146, mass=0.028, cap_rgba=(0.72, 0.16, 0.18, 1.0)), 0.74, (0.32, -0.07), 0.15, (0.34, -0.14)),
        ("slim_10_8mm_noisy", MarkerSpec(barrel_radius=0.0054, length=0.135, mass=0.014, cap_rgba=(0.25, 0.18, 0.68, 1.0)), 0.79, (0.29, -0.09), 0.42, (0.34, -0.04)),
    ]


def eval_pickup_benchmarks(
    benchmarks,
    policy: Optional[ResidualActorCritic],
    obs_rms: Optional[RunningMeanStd],
    device: str = "cpu",
) -> Tuple[float, Dict[str, Dict[str, float]]]:
    def _one(item):
        name, mk, tz, mxy, myaw, pxy = item
        cfg = PickupRLConfig(domain_randomize=False, include_place_phase=True)
        env = G1MarkerPickPlaceEnv(cfg=cfg, seed=77)
        obs, _ = env.reset(marker=mk, table_z=tz, marker_xy=mxy, marker_yaw=myaw, place_xy=pxy)
        # Add realistic small perception offset on the 'noisy' benchmark!
        if "noisy" in name:
            env.obs_marker_xyz += np.array([0.003, -0.003, 0.002])
            env.obs_marker_yaw += 0.04
            env.obs_marker_r += 0.0008
        for _ in range(env._total_steps()):
            if policy is None or obs_rms is None:
                act = np.zeros(env.act_dim, dtype=np.float32)
            else:
                n_obs = obs_rms.normalize(obs)
                with torch.no_grad():
                    act = policy.act_deterministic(torch.as_tensor(n_obs, device=device).unsqueeze(0)).squeeze(0).cpu().numpy()
            obs, _, term, trunc, info = env.step(act)
            if term or trunc:
                break
        res = {
            "diameter_mm": float(mk.barrel_radius * 2000.0),
            "lifted": float(info["lifted_ok"]),
            "placed": float(info["placed_ok"]),
            "max_lift_mm": float(info["max_lift_mm"]),
            "dist_place_mm": float(info["dist_place_mm"]),
            "ep_return": float(info["ep_return"]),
        }
        sc = 120.0 * res["lifted"] + 120.0 * res["placed"] + 0.5 * min(res["max_lift_mm"], 150.0) - 0.35 * min(res["dist_place_mm"], 200.0)
        env.close()
        return name, sc, res

    results: Dict[str, Dict[str, float]] = {}
    scores: List[float] = []
    with ThreadPoolExecutor(max_workers=min(len(benchmarks), 6)) as ex:
        for name, sc, res in ex.map(_one, benchmarks):
            results[name] = res
            scores.append(sc)
    return float(np.mean(scores)), results


def save_pickup_ckpt(path: Path, policy: ResidualActorCritic, obs_rms: RunningMeanStd, cfg: PickupRLConfig, meta: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "obs_dim": policy.actor_net[0].in_features,
            "act_dim": policy.mean_head.out_features,
            "hidden_dim": policy.mean_head.in_features,
            "policy_state": policy.state_dict(),
            "obs_rms": obs_rms.state_dict(),
            "pickup_cfg": cfg.__dict__,
            "meta": meta,
        },
        path,
    )


def record_pickup_reel_mp4(
    out_mp4: Path,
    benchmarks,
    policy: ResidualActorCritic,
    obs_rms: RunningMeanStd,
    device: str = "cpu",
    title_prefix: str = "RL MARKER PICK & PLACE",
) -> None:
    """Record a crisp dual-view (3D Observer + Close-Up Revo 2 Hand) reel across all marker sizes!"""
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    frames: List[np.ndarray] = []
    phase_names = ("APPROACH", "SCOOP & GRASP", "LIFT & ORIENT", "PLACE & RELEASE")

    for name, mk, tz, mxy, myaw, pxy in benchmarks:
        cfg = PickupRLConfig(domain_randomize=False, include_place_phase=True)
        env = G1MarkerPickPlaceEnv(cfg=cfg, seed=77)
        obs, _ = env.reset(marker=mk, table_z=tz, marker_xy=mxy, marker_yaw=myaw, place_xy=pxy)
        if "noisy" in name:
            env.obs_marker_xyz += np.array([0.003, -0.003, 0.002])
            env.obs_marker_yaw += 0.04
            env.obs_marker_r += 0.0008

        last_frame = None
        for step_i in range(env._total_steps()):
            n_obs = obs_rms.normalize(obs)
            with torch.no_grad():
                act = policy.act_deterministic(torch.as_tensor(n_obs, device=device).unsqueeze(0)).squeeze(0).cpu().numpy()
            obs, _, term, trunc, info = env.step(act)
            if step_i % 2 == 0 or term or trunc:
                v1 = env.render("observer_cam", 480, 360)
                v2 = env.render("closeup_cam", 480, 360)
                mid = np.hstack([v1, v2])
                mid[:, 479:481] = 45
                top = np.full((40, 960, 3), 22, dtype=np.uint8)
                bot = np.full((40, 960, 3), 26, dtype=np.uint8)
                ph_str = phase_names[int(info["phase"])]
                cv2.putText(top, f"{title_prefix} | {name.upper()} (OD={mk.barrel_radius*2000:.1f}mm, yaw={np.rad2deg(myaw):+.0f}d)", (14, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (85, 220, 255), 2, cv2.LINE_AA)
                cv2.putText(top, f"PHASE: {ph_str}", (720, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (130, 240, 155), 2, cv2.LINE_AA)
                st_txt = f"Lift: {info['mk_lift_mm']:5.1f}mm (max {info['max_lift_mm']:.0f}mm) | Thumb:{info['f_thumb']:4.1f}N Fingers:{info['f_fingers']:4.1f}N | PlaceErr:{info['dist_place_mm']:4.1f}mm"
                cv2.putText(bot, st_txt, (14, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (235, 238, 242), 1, cv2.LINE_AA)
                badge = "PICK+PLACE OK!" if info["placed_ok"] > 0.5 else ("LIFTED!" if info["lifted_ok"] > 0.5 else "WORKING...")
                bcol = (90, 240, 130) if info["placed_ok"] > 0.5 else ((255, 215, 75) if info["lifted_ok"] > 0.5 else (190, 200, 210))
                cv2.putText(bot, badge, (775, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.52, bcol, 2, cv2.LINE_AA)
                last_frame = np.vstack([top, mid, bot])
                frames.append(last_frame)
            if term or trunc:
                break
        if last_frame is not None:
            for _ in range(18):
                frames.append(last_frame)
        env.close()

    writer = imageio.get_writer(str(out_mp4), fps=20, codec="libx264", quality=7, pixelformat="yuv420p", macro_block_size=1)
    for fr in frames:
        writer.append_data(fr)
    writer.close()


def plot_pickup_curves(history: List[Dict[str, float]], out_png: Path) -> None:
    if not history:
        return
    steps = [h["steps"] / 1000.0 for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.8), dpi=130)
    fig.suptitle("G1 + BrainCo Revo 2 — Any-Size Marker Pick-Up & Place RL (9.6mm to 19.6mm)", fontsize=11, fontweight="bold")
    axes[0].plot(steps, [h["ep_return"] for h in history], color="#0ea5e9", lw=2)
    axes[0].set_title("Episode Return")
    axes[0].set_xlabel("Steps (k)")
    axes[0].grid(alpha=0.25)

    axes[1].plot(steps, [h["lift_rate"] * 100.0 for h in history], color="#10b981", lw=2, label="Pick & Lift %")
    axes[1].plot(steps, [h["place_rate"] * 100.0 for h in history], color="#6366f1", lw=2, label="Full Pick+Place %")
    axes[1].set_title("Success Rate (%)")
    axes[1].set_xlabel("Steps (k)")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)

    axes[2].plot(steps, [h["max_lift_mm"] for h in history], color="#f59e0b", lw=2, label="Mean Lift (mm)")
    axes[2].plot(steps, [h["dist_place_mm"] for h in history], color="#ef4444", lw=2, label="Place Error (mm)")
    axes[2].set_title("Lift Height & Place Precision (mm)")
    axes[2].set_xlabel("Steps (k)")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--total-steps", type=int, default=73728)
    ap.add_argument("--num-envs", type=int, default=8)
    ap.add_argument("--steps-per-env", type=int, default=256)
    ap.add_argument("--hidden-dim", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--save-dir", type=Path, default=Path("outputs/rl_pickup_v1"))
    ap.add_argument("--seed", type=int, default=77)
    args = ap.parse_args()

    args.save_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cpu"

    cfg = PickupRLConfig(domain_randomize=True, include_place_phase=True)
    benchmarks = make_pickup_benchmarks()

    base_sc, base_ev = eval_pickup_benchmarks(benchmarks, None, None, device)
    b_lift = float(np.mean([v["lifted"] for v in base_ev.values()])) * 100.0
    b_place = float(np.mean([v["placed"] for v in base_ev.values()])) * 100.0
    print(f"=== PICKUP BASELINE (0k): score={base_sc:.1f} | lift={b_lift:.0f}% | place={b_place:.0f}% ===", flush=True)
    for k, v in base_ev.items():
        print(f"  [BASE {k:18s}] OD={v['diameter_mm']:.1f}mm lift={v['max_lift_mm']:5.1f}mm ({'OK' if v['lifted'] else 'NO'}) place={'OK' if v['placed'] else 'NO'} d={v['dist_place_mm']:.1f}mm", flush=True)

    vec = ThreadedPickupVecEnv(cfg, num_envs=args.num_envs, base_seed=args.seed)
    policy = ResidualActorCritic(vec.obs_dim, vec.act_dim, hidden=args.hidden_dim)
    # Calm smooth exploration std (~0.165) paired with low-pass smoothed actions -> rapid grasp & place discovery!
    with torch.no_grad():
        policy.log_std.fill_(-1.80)
    obs_rms = RunningMeanStd((vec.obs_dim,))
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr, eps=1e-5)

    obs = vec.reset()
    obs_rms.update(obs)

    batch_size = args.num_envs * args.steps_per_env
    n_updates = max(1, args.total_steps // batch_size)
    best_score = base_sc
    save_pickup_ckpt(args.save_dir / "best.pt", policy, obs_rms, cfg, {"update": 0, "eval_score": base_sc, "eval": base_ev})

    history: List[Dict[str, float]] = []
    t0 = time.time()
    print(f"\n=== Training Any-Size Marker Pick-Up & Place PPO: {n_updates} updates x {batch_size} = {n_updates * batch_size:,} steps ===", flush=True)

    for upd in range(1, n_updates + 1):
        frac = 1.0 - (upd - 1) / max(n_updates, 1)
        lr_now = max(5e-5, args.lr * frac)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now
        ent_coef = 0.004 * frac + 0.0008

        T, N = args.steps_per_env, args.num_envs
        buf_obs = np.zeros((T, N, vec.obs_dim), dtype=np.float32)
        buf_act = np.zeros((T, N, vec.act_dim), dtype=np.float32)
        buf_logp = np.zeros((T, N), dtype=np.float32)
        buf_rew = np.zeros((T, N), dtype=np.float32)
        buf_done = np.zeros((T, N), dtype=np.float32)
        buf_val = np.zeros((T, N), dtype=np.float32)
        ep_summaries: List[Dict] = []

        for t in range(T):
            n_obs = obs_rms.normalize(obs)
            buf_obs[t] = n_obs
            with torch.no_grad():
                dist, val = policy(torch.as_tensor(n_obs))
                act_t = dist.sample()
                logp_t = dist.log_prob(act_t).sum(dim=-1)
            act = np.clip(act_t.numpy(), -1.0, 1.0)
            buf_act[t] = act
            buf_logp[t] = logp_t.numpy()
            buf_val[t] = val.numpy()

            next_obs, rew, done, infos = vec.step(act)
            buf_rew[t] = rew
            buf_done[t] = done
            obs_rms.update(next_obs)
            obs = next_obs
            for inf in infos:
                if "ep_summary" in inf:
                    ep_summaries.append(inf["ep_summary"])

        with torch.no_grad():
            _, last_v_t = policy(torch.as_tensor(obs_rms.normalize(obs)))
            last_v = last_v_t.numpy()

        adv = np.zeros((T, N), dtype=np.float32)
        last_gae = np.zeros(N, dtype=np.float32)
        for t in reversed(range(T)):
            nonterm = 1.0 - buf_done[t]
            next_v = last_v if t == T - 1 else buf_val[t + 1]
            delta = buf_rew[t] + 0.99 * next_v * nonterm - buf_val[t]
            last_gae = delta + 0.99 * 0.95 * nonterm * last_gae
            adv[t] = last_gae
        ret = adv + buf_val

        f_obs = torch.as_tensor(buf_obs.reshape(-1, vec.obs_dim))
        f_act = torch.as_tensor(buf_act.reshape(-1, vec.act_dim))
        f_logp_old = torch.as_tensor(buf_logp.reshape(-1))
        f_adv = torch.as_tensor(adv.reshape(-1))
        f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)
        f_ret = torch.as_tensor(ret.reshape(-1))

        idxs = np.arange(T * N)
        for _ in range(6):
            np.random.shuffle(idxs)
            for s in range(0, T * N, 256):
                mb = idxs[s : s + 256]
                dist, val = policy(f_obs[mb])
                logp = dist.log_prob(f_act[mb]).sum(dim=-1)
                ratio = torch.exp(logp - f_logp_old[mb])
                s1 = ratio * f_adv[mb]
                s2 = torch.clamp(ratio, 0.8, 1.2) * f_adv[mb]
                loss = -torch.min(s1, s2).mean() + 0.5 * ((val - f_ret[mb]) ** 2).mean() - ent_coef * dist.entropy().sum(dim=-1).mean()
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                optimizer.step()

        total_st = upd * batch_size
        elapsed = time.time() - t0
        sps = total_st / max(elapsed, 1e-3)
        if ep_summaries:
            m_ret = float(np.mean([e["ep_return"] for e in ep_summaries]))
            m_lift = float(np.mean([e["lifted_ok"] for e in ep_summaries]))
            m_place = float(np.mean([e["placed_ok"] for e in ep_summaries]))
            m_h = float(np.mean([e["max_lift_mm"] for e in ep_summaries]))
            m_dp = float(np.mean([e["dist_place_mm"] for e in ep_summaries]))
        else:
            m_ret = m_lift = m_place = m_h = m_dp = 0.0

        row = {
            "update": upd, "steps": total_st, "sps": sps, "ep_return": m_ret,
            "lift_rate": m_lift, "place_rate": m_place, "max_lift_mm": m_h, "dist_place_mm": m_dp, "elapsed_s": elapsed,
        }
        history.append(row)
        print(
            f"[PICKUP PPO {upd:03d}/{n_updates:03d} | {total_st/1000:5.1f}k st | {sps:4.0f} st/s | {elapsed:5.1f}s] "
            f"ret={m_ret:6.1f} | lift={m_lift*100:4.0f}% ({m_h:4.0f}mm) | place={m_place*100:4.0f}% (err={m_dp:4.0f}mm)",
            flush=True,
        )
        save_pickup_ckpt(args.save_dir / "latest.pt", policy, obs_rms, cfg, row)

        if upd % 4 == 0 or upd == n_updates:
            ev_sc, ev_res = eval_pickup_benchmarks(benchmarks, policy, obs_rms, device)
            ev_lift = float(np.mean([v["lifted"] for v in ev_res.values()])) * 100.0
            ev_place = float(np.mean([v["placed"] for v in ev_res.values()])) * 100.0
            is_best = ev_sc > best_score
            if is_best:
                best_score = ev_sc
                save_pickup_ckpt(args.save_dir / "best.pt", policy, obs_rms, cfg, {**row, "eval_score": ev_sc, "eval": ev_res})
            ev_str = " | ".join(f"{k.split('_')[0]}({v['diameter_mm']:.0f}m):{'P' if v['placed'] else ('L' if v['lifted'] else '.')}" for k, v in ev_res.items())
            print(f"    [EVAL upd={upd:03d}] score={ev_sc:6.1f} lift={ev_lift:3.0f}% place={ev_place:3.0f}% {'*NEW BEST*' if is_best else ''} :: {ev_str}", flush=True)
            plot_pickup_curves(history, args.save_dir / "pickup_training_curves.png")

    vec.close()

    # Load best checkpoint & record crisp dual-view H.264 showcase MP4 across ALL 6 marker sizes!
    ck = torch.load(args.save_dir / "best.pt", map_location="cpu", weights_only=False)
    best_pol = ResidualActorCritic(ck["obs_dim"], ck["act_dim"], hidden=ck["hidden_dim"])
    best_pol.load_state_dict(ck["policy_state"])
    best_pol.eval()
    best_rms = RunningMeanStd((ck["obs_dim"],))
    best_rms.load_state_dict(ck["obs_rms"])
    reel_mp4 = args.save_dir / "DEMO_any_size_marker_pickup_place.mp4"
    print(f"\n=== Recording Any-Size Marker Pick & Place Showcase Video -> {reel_mp4} ===", flush=True)
    record_pickup_reel_mp4(reel_mp4, benchmarks, best_pol, best_rms, device)
    plot_pickup_curves(history, args.save_dir / "pickup_training_curves.png")
    (args.save_dir / "metrics_history.json").write_text(json.dumps({"history": history, "best_meta": ck["meta"]}, indent=2))
    print(f"ALL DONE! Best pickup eval_score={best_score:.1f} | Video: {reel_mp4}", flush=True)


if __name__ == "__main__":
    main()
