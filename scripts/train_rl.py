"""Train and evaluate the G1 EDU U8 + BrainCo Revo 2 precision residual RL policy with PPO."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import torch

from g1_draw.rl import G1PrecisionDrawEnv, PPOConfig, RLConfig, load_checkpoint, train_ppo


def evaluate_policy(
    rl_cfg: RLConfig,
    checkpoint: Path | None,
    n_episodes: int = 8,
    seed: int = 1000,
    device: str = "cpu",
) -> dict:
    env = G1PrecisionDrawEnv(cfg=rl_cfg, seed=seed)
    pol, rms = None, None
    if checkpoint is not None:
        pol, rms, _ = load_checkpoint(checkpoint, device=device)

    chamfers, ious, recalls, smudges, rets = [], [], [], [], []
    for ep in range(n_episodes):
        obs, info = env.reset(seed=seed + ep)
        while True:
            if pol is None:
                act = np.zeros(env.act_dim, dtype=np.float32)
            else:
                n_obs = rms.normalize(obs)
                act = pol.act_deterministic(torch.as_tensor(n_obs, device=device).unsqueeze(0)).squeeze(0).cpu().numpy()
            obs, _, term, trunc, sinfo = env.step(act)
            if term or trunc:
                m = sinfo["metrics"]
                chamfers.append(m.chamfer_mm)
                ious.append(m.iou)
                recalls.append(m.target_recall_3mm)
                smudges.append(m.smudge_ratio)
                rets.append(sinfo["ep_return"])
                break
    env.close()
    return {
        "chamfer_mm": float(np.mean(chamfers)),
        "iou": float(np.mean(ious)),
        "recall_3mm": float(np.mean(recalls)),
        "smudge_ratio": float(np.mean(smudges)),
        "ep_return": float(np.mean(rets)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--total-steps", type=int, default=4096)
    parser.add_argument("--rollout-steps", type=int, default=512)
    parser.add_argument("--max-ep-steps", type=int, default=160)
    parser.add_argument("--save-dir", type=Path, default=Path("outputs/ppo_precision"))
    parser.add_argument("--device", type=str, default="cpu", help="Use 'cpu' unless GPU lease is active via landlord")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-episodes", type=int, default=6)
    args = parser.parse_args()

    rl_cfg = RLConfig(
        max_episode_steps=args.max_ep_steps,
        domain_randomize=True,
        allowed_surfaces=("whiteboard", "easel", "paper_desk"),
    )
    ppo_cfg = PPOConfig(
        total_steps=args.total_steps,
        rollout_steps=args.rollout_steps,
        device=args.device,
        seed=args.seed,
    )

    print("=== Evaluating Zero-Residual Hybrid IK+Tactile Baseline (held-out randomized surfaces/tools/fonts/SVGs) ===")
    base = evaluate_policy(rl_cfg, checkpoint=None, n_episodes=args.eval_episodes, seed=2026, device=args.device)
    print(
        f"  [Baseline] ret={base['ep_return']:.2f} | chamfer={base['chamfer_mm']:.2f}mm | "
        f"iou={base['iou']:.2f} | recall@3mm={base['recall_3mm']*100:.1f}% | smudge={base['smudge_ratio']*100:.1f}%"
    )

    print(f"\n=== Training PPO Precision Residual Policy ({args.total_steps} steps on {args.device}) ===")
    train_ppo(rl_cfg, ppo_cfg, save_dir=args.save_dir)

    ckpt = args.save_dir / "best.pt" if (args.save_dir / "best.pt").exists() else args.save_dir / "latest.pt"
    print(f"\n=== Evaluating Trained RL Policy ({ckpt}) ===")
    rl_res = evaluate_policy(rl_cfg, checkpoint=ckpt, n_episodes=args.eval_episodes, seed=2026, device=args.device)
    print(
        f"  [RL Policy] ret={rl_res['ep_return']:.2f} | chamfer={rl_res['chamfer_mm']:.2f}mm | "
        f"iou={rl_res['iou']:.2f} | recall@3mm={rl_res['recall_3mm']*100:.1f}% | smudge={rl_res['smudge_ratio']*100:.1f}%"
    )


if __name__ == "__main__":
    main()
