"""True multi-core subprocess & threaded vectorized MuJoCo environments.

Because `g1_draw.rl.__init__` lazy-imports PyTorch, spawned `SubprocVecEnv` workers load only
MuJoCo + NumPy (~50 MB each, zero CUDA DLL commit charge) and scale linearly across CPU cores!
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import multiprocessing as mp
import os
from typing import Any, Dict, List, Tuple
import numpy as np

from .drawing_env import G1PrecisionDrawEnv, RLConfig


def _worker_loop(pipe, rl_cfg: RLConfig, seed: int) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    import cv2
    cv2.setNumThreads(1)

    env = G1PrecisionDrawEnv(cfg=rl_cfg, seed=seed)
    try:
        while True:
            cmd, payload = pipe.recv()
            if cmd == "reset":
                obs, info = env.reset(seed=payload)
                pipe.send((obs, info))
            elif cmd == "step":
                obs, rew, term, trunc, info = env.step(payload)
                done = bool(term or trunc)
                if done:
                    m = info.get("metrics")
                    ep_summary = {
                        "ep_return": float(info.get("ep_return", 0.0)),
                        "dropped": bool(info.get("dropped", False)),
                        "slip_mm": float(info.get("slip_mm", 0.0)),
                        "chamfer_mm": float(m.chamfer_mm) if m is not None else 99.0,
                        "iou": float(m.iou) if m is not None else 0.0,
                        "recall_3mm": float(m.target_recall_3mm) if m is not None else 0.0,
                        "precision_3mm": float(m.ink_precision_3mm) if m is not None else 0.0,
                        "smudge_ratio": float(m.smudge_ratio) if m is not None else 0.0,
                        "force_ok": float(m.force_in_band_ratio) if m is not None else 0.0,
                        "surface": env.sim.surface.kind if env.sim else "",
                        "tool": env.sim.tool.kind if env.sim else "",
                    }
                    obs, reset_info = env.reset()
                    pipe.send((obs, rew, True, {"ep_summary": ep_summary, "reset_info": reset_info}))
                else:
                    pipe.send((obs, rew, False, {}))
            elif cmd == "dims":
                pipe.send((env.obs_dim, env.act_dim))
            elif cmd == "close":
                env.close()
                pipe.close()
                break
    except EOFError:
        env.close()


class SubprocVecEnv:
    """True multi-core CPU subprocess vectorized MuJoCo environment (zero torch inside workers!)."""

    def __init__(self, rl_cfg: RLConfig, num_envs: int = 12, base_seed: int = 42) -> None:
        self.num_envs = int(num_envs)
        ctx = mp.get_context("spawn")
        self.parent_pipes = []
        self.procs = []
        for rank in range(self.num_envs):
            p_conn, c_conn = ctx.Pipe()
            proc = ctx.Process(
                target=_worker_loop,
                args=(c_conn, rl_cfg, base_seed + rank * 1009),
                daemon=True,
            )
            proc.start()
            c_conn.close()
            self.parent_pipes.append(p_conn)
            self.procs.append(proc)

        self.parent_pipes[0].send(("dims", None))
        self.obs_dim, self.act_dim = self.parent_pipes[0].recv()

    def reset(self) -> np.ndarray:
        for p in self.parent_pipes:
            p.send(("reset", None))
        obs_list = [p.recv()[0] for p in self.parent_pipes]
        return np.stack(obs_list, axis=0).astype(np.float32)

    def step(self, actions: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Dict[str, Any]]]:
        for p, act in zip(self.parent_pipes, actions):
            p.send(("step", act))
        obs_l, rew_l, done_l, info_l = [], [], [], []
        for p in self.parent_pipes:
            o, r, d, inf = p.recv()
            obs_l.append(o)
            rew_l.append(r)
            done_l.append(d)
            info_l.append(inf)
        return (
            np.stack(obs_l, axis=0).astype(np.float32),
            np.asarray(rew_l, dtype=np.float32),
            np.asarray(done_l, dtype=np.float32),
            info_l,
        )

    def close(self) -> None:
        for p in self.parent_pipes:
            try:
                p.send(("close", None))
            except Exception:
                pass
        for proc in self.procs:
            proc.join(timeout=3.0)
            if proc.is_alive():
                proc.terminate()


class ThreadedVecEnv:
    """Single-process threaded fallback."""

    def __init__(self, rl_cfg: RLConfig, num_envs: int = 8, base_seed: int = 42) -> None:
        self.num_envs = int(num_envs)
        self.pool = ThreadPoolExecutor(max_workers=self.num_envs)
        self.envs = list(self.pool.map(lambda r: G1PrecisionDrawEnv(cfg=rl_cfg, seed=base_seed + r * 1009), range(self.num_envs)))
        self.obs_dim = self.envs[0].obs_dim
        self.act_dim = self.envs[0].act_dim

    def reset(self) -> np.ndarray:
        return np.stack(list(self.pool.map(lambda e: e.reset()[0], self.envs)), axis=0).astype(np.float32)

    def step(self, actions: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Dict[str, Any]]]:
        def _s(pair):
            e, a = pair
            o, r, tm, tr, inf = e.step(a)
            if tm or tr:
                m = inf.get("metrics")
                s = {
                    "ep_return": float(inf.get("ep_return", 0.0)),
                    "dropped": bool(inf.get("dropped", False)),
                    "slip_mm": float(inf.get("slip_mm", 0.0)),
                    "chamfer_mm": float(m.chamfer_mm) if m else 99.0,
                    "iou": float(m.iou) if m else 0.0,
                    "recall_3mm": float(m.target_recall_3mm) if m else 0.0,
                    "smudge_ratio": float(m.smudge_ratio) if m else 0.0,
                }
                o, _ = e.reset()
                return o, r, True, {"ep_summary": s}
            return o, r, False, {}
        res = list(self.pool.map(_s, zip(self.envs, actions)))
        o, r, d, inf = zip(*res)
        return np.stack(o, axis=0).astype(np.float32), np.asarray(r, np.float32), np.asarray(d, np.float32), list(inf)

    def close(self) -> None:
        for e in self.envs:
            e.close()
        self.pool.shutdown(wait=True)
