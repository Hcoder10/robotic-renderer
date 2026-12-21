"""RL environments, vectorized rollouts, PPO trainer, and video recording.

Uses lazy imports for PyTorch-dependent modules so spawned MuJoCo worker processes never
load CUDA DLLs into virtual memory.
"""

from .drawing_env import G1PrecisionDrawEnv, RLConfig

__all__ = [
    "G1PrecisionDrawEnv",
    "RLConfig",
    "PPOConfig",
    "ResidualActorCritic",
    "RunningMeanStd",
    "save_checkpoint",
    "load_checkpoint",
    "train_ppo",
    "SubprocVecEnv",
    "ThreadedVecEnv",
    "make_standard_benchmarks",
    "record_policy_episode_mp4",
    "stitch_progression_reel",
]


def __getattr__(name: str):
    if name in ("SubprocVecEnv", "ThreadedVecEnv"):
        from . import vec_env
        return getattr(vec_env, name)
    if name in ("PPOConfig", "ResidualActorCritic", "RunningMeanStd", "save_checkpoint", "load_checkpoint", "train_ppo"):
        from . import ppo_trainer
        return getattr(ppo_trainer, name)
    if name in ("make_standard_benchmarks", "record_policy_episode_mp4", "stitch_progression_reel"):
        from . import video_recorder
        return getattr(video_recorder, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
