"""Self-contained PyTorch PPO trainer for G1PrecisionDrawEnv (multi-surface, multi-tool, multi-font)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import time
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

from .drawing_env import G1PrecisionDrawEnv, RLConfig


class RunningMeanStd:
    """Online Welford observation normalizer saved inside checkpoints for sim-to-real deployment."""

    def __init__(self, shape: Tuple[int, ...], eps: float = 1e-4) -> None:
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = eps

    def update(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            x = x[None, :]
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]
        delta = batch_mean - self.mean
        tot = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + (delta ** 2) * self.count * batch_count / tot
        self.mean = new_mean
        self.var = m2 / tot
        self.count = tot

    def normalize(self, x: np.ndarray) -> np.ndarray:
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-6), -8.0, 8.0).astype(np.float32)

    def state_dict(self) -> Dict[str, np.ndarray | float]:
        return {"mean": self.mean, "var": self.var, "count": self.count}

    def load_state_dict(self, d: Dict[str, np.ndarray | float]) -> None:
        self.mean = np.asarray(d["mean"], dtype=np.float64)
        self.var = np.asarray(d["var"], dtype=np.float64)
        self.count = float(d["count"])


class ResidualActorCritic(nn.Module):
    """Smooth LayerNorm MLP actor-critic initialized near zero residual so training starts cleanly."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256) -> None:
        super().__init__()
        self.actor_net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.mean_head = nn.Linear(hidden, act_dim)
        # Near-zero initial residual & calm exploration std (~0.13) so PPO strictly refines crisp baseline!
        nn.init.orthogonal_(self.mean_head.weight, gain=0.008)
        nn.init.zeros_(self.mean_head.bias)
        self.log_std = nn.Parameter(torch.full((act_dim,), -2.05))

        self.critic_net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, obs: torch.Tensor) -> Tuple[Normal, torch.Tensor]:
        h = self.actor_net(obs)
        mean = torch.tanh(self.mean_head(h))
        std = torch.exp(torch.clamp(self.log_std, -3.0, 0.2))
        val = self.critic_net(obs).squeeze(-1)
        return Normal(mean, std), val

    @torch.no_grad()
    def act_deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.mean_head(self.actor_net(obs)))


@dataclass
class PPOConfig:
    total_steps: int = 200_000
    rollout_steps: int = 1024
    minibatch_size: int = 128
    update_epochs: int = 6
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    ent_coef: float = 0.005
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    hidden_dim: int = 256
    device: str = "cpu"  # Default CPU so GPU is never used without an explicit landlord lease!
    seed: int = 42


def save_checkpoint(
    path: Path,
    policy: ResidualActorCritic,
    obs_rms: RunningMeanStd,
    rl_cfg: RLConfig,
    meta: Optional[Dict] = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "obs_dim": policy.actor_net[0].in_features,
            "act_dim": policy.mean_head.out_features,
            "hidden_dim": policy.mean_head.in_features,
            "policy_state": policy.state_dict(),
            "obs_rms": obs_rms.state_dict(),
            "rl_cfg": rl_cfg.__dict__,
            "meta": meta or {},
        },
        path,
    )


def load_checkpoint(path: Path, device: str = "cpu") -> Tuple[ResidualActorCritic, RunningMeanStd, Dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    policy = ResidualActorCritic(ckpt["obs_dim"], ckpt["act_dim"], hidden=ckpt["hidden_dim"]).to(device)
    policy.load_state_dict(ckpt["policy_state"])
    policy.eval()
    rms = RunningMeanStd((ckpt["obs_dim"],))
    rms.load_state_dict(ckpt["obs_rms"])
    return policy, rms, ckpt


def train_ppo(
    rl_cfg: RLConfig,
    ppo_cfg: PPOConfig,
    save_dir: Path,
) -> Tuple[ResidualActorCritic, RunningMeanStd, List[Dict[str, float]]]:
    """Train residual precision RL policy with PPO across randomized surfaces, tools, fonts, UI & SVGs."""
    torch.manual_seed(ppo_cfg.seed)
    np.random.seed(ppo_cfg.seed)
    device = torch.device(ppo_cfg.device)

    env = G1PrecisionDrawEnv(cfg=rl_cfg, seed=ppo_cfg.seed)
    policy = ResidualActorCritic(env.obs_dim, env.act_dim, hidden=ppo_cfg.hidden_dim).to(device)
    obs_rms = RunningMeanStd((env.obs_dim,))
    optimizer = torch.optim.Adam(policy.parameters(), lr=ppo_cfg.lr, eps=1e-5)

    obs, _ = env.reset(seed=ppo_cfg.seed)
    obs_rms.update(obs)

    n_updates = max(1, ppo_cfg.total_steps // ppo_cfg.rollout_steps)
    history: List[Dict[str, float]] = []
    best_chamfer = 999.0
    t0 = time.time()

    for upd in range(1, n_updates + 1):
        # Collect rollout buffer
        buf_obs = np.zeros((ppo_cfg.rollout_steps, env.obs_dim), dtype=np.float32)
        buf_act = np.zeros((ppo_cfg.rollout_steps, env.act_dim), dtype=np.float32)
        buf_logp = np.zeros(ppo_cfg.rollout_steps, dtype=np.float32)
        buf_rew = np.zeros(ppo_cfg.rollout_steps, dtype=np.float32)
        buf_done = np.zeros(ppo_cfg.rollout_steps, dtype=np.float32)
        buf_val = np.zeros(ppo_cfg.rollout_steps, dtype=np.float32)

        ep_chamfers: List[float] = []
        ep_ious: List[float] = []
        ep_returns: List[float] = []

        for step in range(ppo_cfg.rollout_steps):
            n_obs = obs_rms.normalize(obs)
            buf_obs[step] = n_obs
            with torch.no_grad():
                dist, val = policy(torch.as_tensor(n_obs, device=device).unsqueeze(0))
                act_t = dist.sample()
                logp_t = dist.log_prob(act_t).sum(dim=-1)
            act = np.clip(act_t.squeeze(0).cpu().numpy(), -1.0, 1.0)
            buf_act[step] = act
            buf_logp[step] = float(logp_t.item())
            buf_val[step] = float(val.item())

            next_obs, rew, term, trunc, info = env.step(act)
            buf_rew[step] = rew
            buf_done[step] = float(term or trunc)
            obs_rms.update(next_obs)

            if term or trunc:
                ep_returns.append(float(info.get("ep_return", 0.0)))
                if "metrics" in info:
                    m = info["metrics"]
                    ep_chamfers.append(m.chamfer_mm)
                    ep_ious.append(m.iou)
                obs, _ = env.reset()
                obs_rms.update(obs)
            else:
                obs = next_obs

        # GAE advantages & returns
        with torch.no_grad():
            _, last_val = policy(torch.as_tensor(obs_rms.normalize(obs), device=device).unsqueeze(0))
            last_v = float(last_val.item())

        adv = np.zeros(ppo_cfg.rollout_steps, dtype=np.float32)
        last_gae = 0.0
        for t in reversed(range(ppo_cfg.rollout_steps)):
            next_nonterm = 1.0 - buf_done[t]
            next_v = last_v if t == ppo_cfg.rollout_steps - 1 else buf_val[t + 1]
            delta = buf_rew[t] + ppo_cfg.gamma * next_v * next_nonterm - buf_val[t]
            last_gae = delta + ppo_cfg.gamma * ppo_cfg.gae_lambda * next_nonterm * last_gae
            adv[t] = last_gae
        ret = adv + buf_val
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        # PPO minibatch updates
        t_obs = torch.as_tensor(buf_obs, device=device)
        t_act = torch.as_tensor(buf_act, device=device)
        t_logp_old = torch.as_tensor(buf_logp, device=device)
        t_adv = torch.as_tensor(adv, device=device)
        t_ret = torch.as_tensor(ret, device=device)

        idxs = np.arange(ppo_cfg.rollout_steps)
        pg_losses, vf_losses = [], []
        for _ in range(ppo_cfg.update_epochs):
            np.random.shuffle(idxs)
            for start in range(0, ppo_cfg.rollout_steps, ppo_cfg.minibatch_size):
                mb = idxs[start : start + ppo_cfg.minibatch_size]
                dist, val = policy(t_obs[mb])
                logp = dist.log_prob(t_act[mb]).sum(dim=-1)
                ratio = torch.exp(logp - t_logp_old[mb])
                surr1 = ratio * t_adv[mb]
                surr2 = torch.clamp(ratio, 1.0 - ppo_cfg.clip_eps, 1.0 + ppo_cfg.clip_eps) * t_adv[mb]
                pg_loss = -torch.min(surr1, surr2).mean()
                vf_loss = 0.5 * ((val - t_ret[mb]) ** 2).mean()
                ent = dist.entropy().sum(dim=-1).mean()
                loss = pg_loss + ppo_cfg.vf_coef * vf_loss - ppo_cfg.ent_coef * ent

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), ppo_cfg.max_grad_norm)
                optimizer.step()
                pg_losses.append(float(pg_loss.item()))
                vf_losses.append(float(vf_loss.item()))

        mean_ret = float(np.mean(ep_returns)) if ep_returns else float(np.sum(buf_rew))
        mean_chamf = float(np.mean(ep_chamfers)) if ep_chamfers else -1.0
        mean_iou = float(np.mean(ep_ious)) if ep_ious else -1.0
        row = {
            "update": upd,
            "steps": upd * ppo_cfg.rollout_steps,
            "ep_return": mean_ret,
            "chamfer_mm": mean_chamf,
            "iou": mean_iou,
            "pg_loss": float(np.mean(pg_losses)),
            "vf_loss": float(np.mean(vf_losses)),
            "elapsed_s": time.time() - t0,
        }
        history.append(row)
        print(
            f"[PPO upd {upd:03d}/{n_updates:03d} | {row['steps']:6d} steps | {row['elapsed_s']:5.1f}s] "
            f"ret={mean_ret:7.2f}  chamfer={mean_chamf:5.2f}mm  iou={mean_iou:4.2f}  "
            f"vf={row['vf_loss']:.3f}",
            flush=True,
        )

        save_checkpoint(save_dir / "latest.pt", policy, obs_rms, rl_cfg, meta=row)
        if 0.0 <= mean_chamf < best_chamfer:
            best_chamfer = mean_chamf
            save_checkpoint(save_dir / "best.pt", policy, obs_rms, rl_cfg, meta=row)

    env.close()
    return policy, obs_rms, history
