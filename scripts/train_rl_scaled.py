"""Scaled multi-core vectorized PPO training script with live milestone H.264 video generation."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from typing import Dict, List, Tuple
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from g1_draw.rl.drawing_env import RLConfig
from g1_draw.rl.ppo_trainer import (
    PPOConfig,
    ResidualActorCritic,
    RunningMeanStd,
    save_checkpoint,
)
from g1_draw.rl.vec_env import ThreadedVecEnv
from g1_draw.rl.video_recorder import (
    make_standard_benchmarks,
    record_policy_episode_mp4,
    stitch_progression_reel,
)


def plot_training_curves(history: List[Dict[str, float]], out_png: Path) -> None:
    if not history:
        return
    steps = [h["steps"] / 1000.0 for h in history]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.8), dpi=130)
    fig.suptitle("Unitree G1 EDU U8 + BrainCo Revo 2 — Precision & Anti-Slip RL Training", fontsize=12, fontweight="bold")

    axes[0, 0].plot(steps, [h["ep_return"] for h in history], color="#0ea5e9", lw=2)
    axes[0, 0].set_title("Episode Return (Higher = Better)")
    axes[0, 0].set_xlabel("Steps (k)")
    axes[0, 0].grid(alpha=0.25)

    axes[0, 1].plot(steps, [h["chamfer_mm"] for h in history], color="#ef4444", lw=2)
    axes[0, 1].set_title("Physical Ink Chamfer Error (mm, Lower = Better)")
    axes[0, 1].set_xlabel("Steps (k)")
    axes[0, 1].grid(alpha=0.25)

    axes[1, 0].plot(steps, [h["recall_3mm"] * 100.0 for h in history], color="#10b981", lw=2, label="Recall@3mm %")
    axes[1, 0].plot(steps, [h["iou"] * 100.0 for h in history], color="#6366f1", lw=2, label="IoU %")
    axes[1, 0].set_title("Drawing Fidelity (%)")
    axes[1, 0].set_xlabel("Steps (k)")
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(alpha=0.25)

    ax_r = axes[1, 1]
    ax_r.plot(steps, [h["drop_rate"] * 100.0 for h in history], color="#f97316", lw=2, label="Drop Rate %")
    ax_r.plot(steps, [h["slip_mm"] for h in history], color="#8b5cf6", lw=2, label="In-Hand Slip (mm)")
    ax_r.set_title("BrainCo Revo 2 Anti-Slip & Grip Retention")
    ax_r.set_xlabel("Steps (k)")
    ax_r.legend(fontsize=8)
    ax_r.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_png)
    plt.close(fig)


def make_real_gantry_stress_benchmarks():
    """Harsh real-G1 gantry stress suite: waist-locked 7-DOF, 0.85 rad/s, ZERO vis-servo, thin marker, wide calib/tilt/PD noise."""
    from g1_draw.corpus.fonts import text_to_strokes
    from g1_draw.corpus.svg_parser import fit_strokes_to_box
    from g1_draw.corpus.ui_widgets import DrawingTask, build_openui_flowchart_task
    from g1_draw.sim.configs import SurfaceConfig, ToolConfig, TOOLS

    # 1) Exact match to user's real G1 + 22x14cm flat whiteboard on folding table + thin Expo marker + harsh noise!
    s1 = SurfaceConfig(
        kind="flat_whiteboard",
        width=0.22,
        height=0.14,
        center=(0.321, -0.068, 0.75),
        tilt_from_vertical_rad=float(np.deg2rad(87.0)),
        yaw_rad=0.10,
        friction_scale=1.25,
        border_width=0.020,
    )
    base_m = TOOLS["dry_erase"]
    t_thin = ToolConfig(
        kind=base_m.kind,
        name="Thin Dry-Erase Marker",
        length=base_m.length,
        tip_offset=base_m.tip_offset + 0.006,
        barrel_radius=0.0058,
        tip_radius=base_m.tip_radius,
        mass=base_m.mass * 0.90,
        ink_width_mm=base_m.ink_width_mm,
        ink_rgb=base_m.ink_rgb,
        barrel_rgba=base_m.barrel_rgba,
        tip_rgba=base_m.tip_rgba,
        friction_coeff=base_m.friction_coeff * 1.20,
        axial_stiffness=base_m.axial_stiffness * 0.80,
        axial_damping=base_m.axial_damping,
        f_min=base_m.f_min,
        f_target=base_m.f_target,
        f_max=base_m.f_max,
        preferred_tilt_rad=base_m.preferred_tilt_rad,
        max_tilt_rad=base_m.max_tilt_rad,
        revo2_grasp_q=TOOLS["pencil"].revo2_grasp_q,
    )
    raw1, _ = text_to_strokes("HI G1!\nA->B->C", 0.0, 0.0, 0.04, style="sans")
    task1 = DrawingTask("gantry_hi_abc", "font", fit_strokes_to_box(raw1, -0.36 * s1.width, -0.32 * s1.height, 0.36 * s1.width, 0.32 * s1.height))

    # 2) Shifted/rotated uneven flat table (reachable locked-waist gantry) + opposite PD/calib/tilt perturbation!
    s2 = SurfaceConfig(
        kind="flat_whiteboard",
        width=0.24,
        height=0.15,
        center=(0.345, -0.095, 0.72),
        tilt_from_vertical_rad=float(np.deg2rad(85.5)),
        yaw_rad=-0.18,
        friction_scale=0.75,
        border_width=0.020,
    )
    task2 = build_openui_flowchart_task(s2.width, s2.height, nodes=("ASK", "UI", "G1"), font_style="sans")

    return [
        (
            "gantry_real_thin",
            s1,
            t_thin,
            task1,
            (0.0012, -0.0012, 0.0032),
            (0.026, -0.020),
            0.88,
            0.90,
            2,
            0.0035,
        ),
        (
            "gantry_shifted_tilt",
            s2,
            TOOLS["dry_erase"],
            task2,
            (-0.0015, 0.0012, -0.0030),
            (-0.028, 0.022),
            1.14,
            0.95,
            2,
            0.0040,
        ),
    ]


def eval_benchmarks_deterministic(
    benchmarks,
    policy: ResidualActorCritic | None,
    obs_rms: RunningMeanStd | None,
    device: str,
    include_gantry_stress: bool = True,
) -> Tuple[float, Dict[str, Dict[str, float]]]:
    """Fast parallel deterministic held-out evaluation across standard + harsh real-G1 gantry stress benchmarks."""
    from concurrent.futures import ThreadPoolExecutor
    from g1_draw.rl.drawing_env import G1PrecisionDrawEnv

    items = [("std", b) for b in benchmarks]
    if include_gantry_stress:
        items.extend([("gantry", b) for b in make_real_gantry_stress_benchmarks()])

    def _run_one(wrapped):
        kind, item = wrapped
        if kind == "std":
            bname, surf, tool, task, coff = item
            cfg = RLConfig(domain_randomize=False, canvas_res=(320, 240))
            env = G1PrecisionDrawEnv(cfg=cfg, fixed_surface=surf, fixed_tool=tool, fixed_task=task, seed=7)
            obs, _ = env.reset(surface=surf, tool=tool, task=task, full_task=True)
            assert env.sim is not None
            env.sim.calib_offset_m = np.asarray(coff, dtype=np.float64)
            env.sim.sway_amp_m = 0.002
        else:
            bname, surf, tool, task, coff, ctilt, pd_sc, vel_lim, act_del, sway_m = item
            cfg = RLConfig(
                domain_randomize=False,
                canvas_res=(320, 240),
                force_lock_waist=True,
                force_vis_servo=False,
                force_vel_limit=vel_lim,
            )
            env = G1PrecisionDrawEnv(cfg=cfg, fixed_surface=surf, fixed_tool=tool, fixed_task=task, seed=19)
            obs, _ = env.reset(surface=surf, tool=tool, task=task, full_task=True)
            assert env.sim is not None
            env.sim.calib_offset_m = np.asarray(coff, dtype=np.float64)
            env.sim.calib_tilt_err_rad = np.asarray(ctilt, dtype=np.float64)
            env.sim.sway_amp_m = float(sway_m)
            env.sim.sensor_noise_scale = 1.0
            env._action_delay = int(act_del)
            env._act_queue.clear()
            for _ in range(env._action_delay):
                env._act_queue.append(np.zeros(env.act_dim, dtype=np.float64))
            for jn in env.sim.act_id:
                if "shoulder" in jn or "elbow" in jn or "wrist" in jn:
                    aid = env.sim.act_id[jn]
                    env.sim.model.actuator_gainprm[aid, 0] *= pd_sc
                    env.sim.model.actuator_biasprm[aid, 1] *= pd_sc

        max_slip = 0.0
        max_pdrift = 0.0
        dropped = False
        for _ in range(9500):
            if policy is None or obs_rms is None:
                act = np.zeros(env.act_dim, dtype=np.float32)
            else:
                n_obs = obs_rms.normalize(obs)
                with torch.no_grad():
                    act = policy.act_deterministic(torch.as_tensor(n_obs, device=device).unsqueeze(0)).squeeze(0).cpu().numpy()
            obs, _, term, trunc, info = env.step(act)
            max_slip = max(max_slip, float(info.get("slip_mm", 0.0)))
            max_pdrift = max(max_pdrift, float(info.get("paper_drift_mm", 0.0)))
            dropped = dropped or bool(info.get("dropped", False))
            if term or trunc:
                break

        m = env.sim.canvas.compute_metrics()
        env.close()
        res = {
            "chamfer_mm": float(m.chamfer_mm),
            "recall_1_5mm": float(m.target_recall_1_5mm),
            "recall_3mm": float(m.target_recall_3mm),
            "iou": float(m.iou),
            "smudge_ratio": float(m.smudge_ratio),
            "max_slip_mm": float(max_slip),
            "max_paper_drift_mm": float(max_pdrift),
            "dropped": float(dropped),
        }
        # Sub-millimeter fine-detail calligraphy + arrow sharpness + continuity + anti-slip score
        sc = (
            85.0 * float(m.target_recall_1_5mm)
            + 65.0 * float(m.target_recall_3mm)
            + 90.0 * float(m.iou)
            - 18.0 * min(float(m.chamfer_mm), 20.0)
            - 70.0 * float(m.smudge_ratio)
            - 0.35 * min(float(max_slip), 40.0)
            - 2.0 * min(float(max_pdrift), 30.0)
            - (140.0 if dropped else 0.0)
        )
        # Extra 1.4x weight on real-G1 gantry stress benchmarks so best.pt strictly dominates real hardware transfer!
        w_sc = 1.4 if kind == "gantry" else 1.0
        return bname, sc * w_sc, w_sc, res

    results: Dict[str, Dict[str, float]] = {}
    w_sum = 0.0
    sc_sum = 0.0
    with ThreadPoolExecutor(max_workers=min(len(items), 7)) as ex:
        for bname, wsc, w, res in ex.map(_run_one, items):
            results[bname] = res
            sc_sum += wsc
            w_sum += w
    return float(sc_sum / max(w_sum, 1e-6)), results


def record_milestone_suite(
    stage_tag: str,
    stage_title: str,
    video_dir: Path,
    benchmarks,
    policy: ResidualActorCritic | None,
    obs_rms: RunningMeanStd | None,
    device: str,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Path]]:
    results: Dict[str, Dict[str, float]] = {}
    paths: Dict[str, Path] = {}
    for bname, surf, tool, task, coff in benchmarks:
        mp4 = video_dir / f"{bname}_{stage_tag}.mp4"
        res = record_policy_episode_mp4(
            mp4,
            surface=surf,
            tool=tool,
            task=task,
            stage_label=stage_title,
            policy=policy,
            obs_rms=obs_rms,
            device=device,
            calib_offset_m=coff,
            sway_amp_m=0.002,
            frame_stride=12,
            fps=20,
            max_steps=9500,
        )
        results[bname] = res
        paths[bname] = mp4
        print(
            f"    [VIDEO {mp4.name}] Chamfer={res['chamfer_mm']:.2f}mm | Rec@1.5={res['recall_1_5mm']*100:.1f}% | "
            f"Rec@3mm={res['recall_3mm']*100:.1f}% | IoU={res['iou']:.2f} | Smudge={res['smudge_ratio']*100:.1f}% | "
            f"MaxSlip={res['max_slip_mm']:.1f}mm {'(DROPPED)' if res['dropped'] else '(HELD)'}",
            flush=True,
        )
    return results, paths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--total-steps", type=int, default=81920)
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--steps-per-env", type=int, default=256)
    parser.add_argument("--max-ep-steps", type=int, default=160)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--device", type=str, default="cpu", help="Keep cpu unless landlord GPU lease is active")
    parser.add_argument("--save-dir", type=Path, default=Path("outputs/rl_precision_v3"))
    parser.add_argument("--resume-from", type=Path, default=None, help="Optional checkpoint to warm-start policy & obs_rms")
    parser.add_argument("--skip-baseline-videos", action="store_true", help="Skip re-recording 0k baseline MP4s")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fast-videos", action="store_true", help="Record only baseline + final videos (skip mid-run renders)")
    args = parser.parse_args()

    args.save_dir.mkdir(parents=True, exist_ok=True)
    video_dir = args.save_dir / "videos"
    video_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)

    rl_cfg = RLConfig(
        max_episode_steps=args.max_ep_steps,
        domain_randomize=True,
        allowed_surfaces=("flat_whiteboard", "whiteboard", "easel", "paper_desk"),
        calib_pos_noise_m=0.0045,
        calib_tilt_noise_rad=0.036,
        sway_amp_max_m=0.0048,
        sim2real_pd_noise=0.20,
        sim2real_per_joint_pd_jitter=0.12,
        sim2real_damping_noise=0.32,
        sim2real_gravity_comp_noise=0.12,
        sim2real_action_delay_max=3,
        force_bias_range_n=0.35,
        force_noise_n=0.22,
        tip_calib_noise_m=0.0022,
        lock_waist_prob=0.65,
        vis_servo_prob=0.15,
        vel_limit_range=(0.85, 3.0),
        canvas_res=(320, 240),  # fast raster scoring inside parallel RL workers
    )

    benchmarks = make_standard_benchmarks()

    # Stage 0: Record Baseline (0k steps) videos BEFORE any RL training (optional)
    milestone_clips: Dict[str, List[Path]] = {b[0]: [] for b in benchmarks}
    milestone_logs: Dict[str, Dict] = {}
    if not args.skip_baseline_videos:
        print("=== STAGE 0: Recording Baseline (0k steps, Zero-Residual Hybrid IK) Videos ===", flush=True)
        res0, p0 = record_milestone_suite("000k_baseline", "STAGE 0: BASELINE (0k steps)", video_dir, benchmarks, None, None, args.device)
        milestone_logs["000k_baseline"] = res0
        for k, p in p0.items():
            milestone_clips[k].append(p)

    # Launch parallel GIL-releasing threaded MuJoCo workers (zero extra pagefile memory!)
    print(f"\n=== Launching {args.num_envs} threaded MuJoCo CPU workers (G1_29 + official Revo 2) ===", flush=True)
    vec = ThreadedVecEnv(rl_cfg, num_envs=args.num_envs, base_seed=args.seed)
    policy = ResidualActorCritic(vec.obs_dim, vec.act_dim, hidden=args.hidden_dim).to(device)
    obs_rms = RunningMeanStd((vec.obs_dim,))
    if args.resume_from is not None and args.resume_from.exists():
        from g1_draw.rl.ppo_trainer import load_checkpoint
        resumed_pol, resumed_rms, _ = load_checkpoint(args.resume_from, device=args.device)
        policy.load_state_dict(resumed_pol.state_dict())
        # Refresh exploration log_std gently so PPO explores the wider sim2real DR space cleanly
        with torch.no_grad():
            policy.log_std.fill_(-1.90)
        obs_rms.load_state_dict(resumed_rms.state_dict())
        obs_rms.count = min(obs_rms.count, 10000.0)  # allow smooth adaptation to wider DR stats
        print(f"=== Warm-started from {args.resume_from} ===", flush=True)
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr, eps=1e-5)

    obs = vec.reset()
    obs_rms.update(obs)

    batch_size = args.num_envs * args.steps_per_env
    n_updates = max(1, args.total_steps // batch_size)
    # Schedule 2 intermediate video milestones + final video
    mid1 = max(1, n_updates // 4)
    mid2 = max(2, (n_updates * 3) // 5)
    video_updates = {} if args.fast_videos else {mid1: "stage1_early", mid2: "stage2_mid"}

    history: List[Dict[str, float]] = []
    # Anchor best_score at the deterministic baseline (or resumed ckpt) so best.pt strictly improves!
    base_score, base_ev = eval_benchmarks_deterministic(benchmarks, None, None, args.device)
    print(f"=== Zero-Residual Baseline eval_score = {base_score:.2f} ===", flush=True)
    if args.resume_from is not None and args.resume_from.exists():
        init_score, init_ev = eval_benchmarks_deterministic(benchmarks, policy, obs_rms, args.device)
        print(f"=== Warm-Start ({args.resume_from.name}) eval_score = {init_score:.2f} ===", flush=True)
        best_score = max(base_score, init_score)
        save_checkpoint(args.save_dir / "best.pt", policy, obs_rms, rl_cfg, meta={"update": 0, "eval_score": init_score, "eval": init_ev})
    else:
        best_score = base_score
        save_checkpoint(args.save_dir / "best.pt", policy, obs_rms, rl_cfg, meta={"update": 0, "eval_score": base_score, "eval": base_ev})
    t0 = time.time()

    print(
        f"=== Starting Vectorized PPO: {n_updates} updates x {batch_size} steps = {n_updates * batch_size:,} steps ===",
        flush=True,
    )

    for upd in range(1, n_updates + 1):
        # Anneal LR and exploration entropy smoothly
        frac = 1.0 - (upd - 1) / max(n_updates, 1)
        lr_now = max(4e-5, args.lr * frac)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now
        ent_coef = 0.0025 * frac + 0.0005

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
                dist, val = policy(torch.as_tensor(n_obs, device=device))
                act_t = dist.sample()
                logp_t = dist.log_prob(act_t).sum(dim=-1)
            act = np.clip(act_t.cpu().numpy(), -1.0, 1.0)
            buf_act[t] = act
            buf_logp[t] = logp_t.cpu().numpy()
            buf_val[t] = val.cpu().numpy()

            next_obs, rew, done, infos = vec.step(act)
            buf_rew[t] = rew
            buf_done[t] = done
            obs_rms.update(next_obs)
            obs = next_obs

            for inf in infos:
                if "ep_summary" in inf:
                    ep_summaries.append(inf["ep_summary"])

        # GAE across all N parallel workers
        with torch.no_grad():
            _, last_val_t = policy(torch.as_tensor(obs_rms.normalize(obs), device=device))
            last_v = last_val_t.cpu().numpy()

        adv = np.zeros((T, N), dtype=np.float32)
        last_gae = np.zeros(N, dtype=np.float32)
        gamma, lam = 0.99, 0.95
        for t in reversed(range(T)):
            nonterm = 1.0 - buf_done[t]
            next_v = last_v if t == T - 1 else buf_val[t + 1]
            delta = buf_rew[t] + gamma * next_v * nonterm - buf_val[t]
            last_gae = delta + gamma * lam * nonterm * last_gae
            adv[t] = last_gae
        ret = adv + buf_val

        # Flatten (T*N, ...) for PPO minibatch epochs
        f_obs = torch.as_tensor(buf_obs.reshape(-1, vec.obs_dim), device=device)
        f_act = torch.as_tensor(buf_act.reshape(-1, vec.act_dim), device=device)
        f_logp_old = torch.as_tensor(buf_logp.reshape(-1), device=device)
        f_adv = torch.as_tensor(adv.reshape(-1), device=device)
        f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)
        f_ret = torch.as_tensor(ret.reshape(-1), device=device)

        idxs = np.arange(T * N)
        mb_size = 256
        for _ in range(6):
            np.random.shuffle(idxs)
            for s in range(0, T * N, mb_size):
                mb = idxs[s : s + mb_size]
                dist, val = policy(f_obs[mb])
                logp = dist.log_prob(f_act[mb]).sum(dim=-1)
                ratio = torch.exp(logp - f_logp_old[mb])
                s1 = ratio * f_adv[mb]
                s2 = torch.clamp(ratio, 0.8, 1.2) * f_adv[mb]
                pg_loss = -torch.min(s1, s2).mean()
                vf_loss = 0.5 * ((val - f_ret[mb]) ** 2).mean()
                ent = dist.entropy().sum(dim=-1).mean()
                loss = pg_loss + 0.5 * vf_loss - ent_coef * ent

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                optimizer.step()

        total_env_steps = upd * batch_size
        elapsed = time.time() - t0
        sps = total_env_steps / max(elapsed, 1e-3)

        if ep_summaries:
            m_ret = float(np.mean([e["ep_return"] for e in ep_summaries]))
            m_chamf = float(np.mean([min(e["chamfer_mm"], 50.0) for e in ep_summaries]))
            m_iou = float(np.mean([e["iou"] for e in ep_summaries]))
            m_rec = float(np.mean([e["recall_3mm"] for e in ep_summaries]))
            m_smudge = float(np.mean([e["smudge_ratio"] for e in ep_summaries]))
            m_slip = float(np.mean([e["slip_mm"] for e in ep_summaries]))
            m_drop = float(np.mean([float(e["dropped"]) for e in ep_summaries]))
        else:
            m_ret, m_chamf, m_iou, m_rec, m_smudge, m_slip, m_drop = 0.0, 50.0, 0.0, 0.0, 0.0, 0.0, 0.0

        row = {
            "update": upd,
            "steps": total_env_steps,
            "sps": sps,
            "ep_return": m_ret,
            "chamfer_mm": m_chamf,
            "iou": m_iou,
            "recall_3mm": m_rec,
            "smudge_ratio": m_smudge,
            "slip_mm": m_slip,
            "drop_rate": m_drop,
            "elapsed_s": elapsed,
        }
        history.append(row)
        print(
            f"[PPO {upd:03d}/{n_updates:03d} | {total_env_steps/1000:5.1f}k st | {sps:4.0f} st/s | {elapsed:5.1f}s] "
            f"ret={m_ret:6.1f} | chamf={m_chamf:5.2f}mm | rec3={m_rec*100:4.1f}% | iou={m_iou:.2f} | "
            f"slip={m_slip:4.1f}mm | drop={m_drop*100:4.1f}%",
            flush=True,
        )

        # Save latest & select best.pt strictly via deterministic held-out 4-surface benchmark evaluation!
        save_checkpoint(args.save_dir / "latest.pt", policy, obs_rms, rl_cfg, meta=row)
        if upd >= 3 and (upd % 4 == 0 or upd == n_updates or upd in video_updates):
            eval_score, eval_res = eval_benchmarks_deterministic(benchmarks, policy, obs_rms, args.device)
            ev_str = " | ".join(
                f"{k.split('_')[0]}:{v['chamfer_mm']:.2f}mm/r1.5={v['recall_1_5mm']*100:.0f}%{'(D)' if v['dropped'] else ''}"
                for k, v in eval_res.items()
            )
            is_best = eval_score > best_score
            if is_best:
                best_score = eval_score
                save_checkpoint(args.save_dir / "best.pt", policy, obs_rms, rl_cfg, meta={**row, "eval_score": eval_score, "eval": eval_res})
            print(f"    [EVAL upd={upd:03d}] score={eval_score:6.2f} {'*NEW BEST*' if is_best else ''} :: {ev_str}", flush=True)

        # Record live milestone progression videos!
        if upd in video_updates:
            tag = f"{total_env_steps // 1000:03d}k_{video_updates[upd]}"
            save_checkpoint(args.save_dir / f"ckpt_{tag}.pt", policy, obs_rms, rl_cfg, meta=row)
            title = f"RL MILESTONE ({total_env_steps // 1000}k steps)"
            print(f"\n  >>> Recording {title} benchmark videos...", flush=True)
            mres, mpaths = record_milestone_suite(tag, title, video_dir, benchmarks, policy, obs_rms, args.device)
            milestone_logs[tag] = mres
            for k, p in mpaths.items():
                milestone_clips[k].append(p)
            plot_training_curves(history, args.save_dir / "training_curves.png")

    vec.close()

    # Load best checkpoint for final showcase videos!
    from g1_draw.rl.ppo_trainer import load_checkpoint
    best_pol, best_rms, best_meta = load_checkpoint(args.save_dir / "best.pt", device=args.device)
    final_k = (n_updates * batch_size) // 1000
    print(f"\n=== FINAL STAGE: Recording Best RL Policy ({final_k}k steps) Videos ===", flush=True)
    fres, fpaths = record_milestone_suite(
        f"{final_k:03d}k_final", f"FINAL RL POLICY ({final_k}k steps)", video_dir, benchmarks, best_pol, best_rms, args.device
    )
    milestone_logs["final"] = fres
    for k, p in fpaths.items():
        milestone_clips[k].append(p)

    # Stitch progression reels per surface (Baseline -> Early -> Mid -> Final in one MP4 each!)
    print("\n=== Stitching Side-by-Side Progression Reels ===", flush=True)
    for bname, clips in milestone_clips.items():
        reel_path = video_dir / f"PROGRESSION_{bname}.mp4"
        stitch_progression_reel(clips, reel_path, fps=20)
        sz_mb = reel_path.stat().st_size / (1024 * 1024)
        print(f"  Saved progression reel: {reel_path.name} ({sz_mb:.2f} MB)", flush=True)

    plot_training_curves(history, args.save_dir / "training_curves.png")
    (args.save_dir / "metrics_history.json").write_text(
        json.dumps({"history": history, "milestones": milestone_logs}, indent=2)
    )
    print(f"\nALL DONE! Outputs saved to: {args.save_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
