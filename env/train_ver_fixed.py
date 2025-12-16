# train.py
import os
import time
import numpy as np

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv, VecMonitor
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
from stable_baselines3.common.utils import set_random_seed

from boss_fight_env_dash_fixed_ import BossFightEnv  # 改成你的实际import

def make_env(rank: int, seed: int = 0, max_steps: int = 10800):
    def _init():
        env = BossFightEnv(render_mode=None, max_steps=max_steps)
        env = Monitor(env)
        env.reset(seed=seed + rank)
        return env
    return _init

def main():
    run_name = time.strftime("env_dash_%Y%m%d_%H%M%S")
    save_dir = os.path.join("models", run_name)
    log_dir  = os.path.join("logs", run_name)
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    seed = 42
    set_random_seed(seed)

    # ===== 并行环境数量（按你24核建议先 8 或 12）=====
    n_envs = 12

    train_env = SubprocVecEnv([make_env(i, seed=seed) for i in range(n_envs)])
    train_env = VecMonitor(train_env, filename=os.path.join(log_dir, "monitor.csv"))

    eval_env = DummyVecEnv([make_env(999, seed=seed + 10_000)])
    eval_env = VecMonitor(eval_env)

    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=os.path.join(save_dir, "best"),
        log_path=log_dir,
        eval_freq=25_000,          
        n_eval_episodes=10,
        deterministic=True,
        render=False
    )

    ckpt_cb = CheckpointCallback(
        save_freq=200_000,
        save_path=os.path.join(save_dir, "ckpt"),
        name_prefix="ppo"
    )

    # PPO 关键：batch = n_envs * n_steps
    model = PPO(
        "MlpPolicy",
        train_env,
        n_steps=1024,              # 8*512=4096 samples/update
        batch_size=1024,
        n_epochs=10,
        gamma=0.9995,
        gae_lambda=0.95,
        learning_rate=2.5e-4,
        ent_coef=0.05,            # 加点探索，学躲dash更快
        clip_range=0.2,
        vf_coef=0.5,
        max_grad_norm=0.5,
        tensorboard_log=log_dir,
        verbose=1,
        seed=seed,
    )

    total_timesteps = 10_000_000  # 你常用的 10M
    model.learn(total_timesteps=total_timesteps, callback=[eval_cb, ckpt_cb])

    model.save(os.path.join(save_dir, "ppo_final"))
    train_env.close()
    eval_env.close()

if __name__ == "__main__":
    main()
