import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

from boss_fight_env_dash import BossFightEnv  
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback


def make_env(w_hurt, w_hit, w_idle, max_steps=10800):
    """创建环境工厂函数（保持和你原脚本一致风格）"""
    def _init():
        return BossFightEnv(
            render_mode=None,
            max_steps=max_steps,  
            w_hurt=w_hurt,
            w_hit=w_hit,
            w_idle=w_idle
        )
    return _init


def train():
    # === v4 风格奖励权重（显式写在训练脚本里）===
    w_hurt = 0.8
    w_hit = 0.8
    w_idle = -0.0001
    max_steps = 10800

    # === 训练配置 ===
    n_envs_train = 8
    n_envs_eval = 2
    total_timesteps = 20_000_000  # ✅ 20M

    print("=" * 60)
    print("训练配置 (DASH 环境):")
    print("=" * 60)
    print(f"环境: BossFightEnv (dash)")
    print(f"单局限制: {max_steps}步 = {max_steps/60:.0f}秒")
    print(f"奖励权重: hurt={w_hurt}, hit={w_hit}, idle={w_idle}")
    print(f"并行环境数: train={n_envs_train}, eval={n_envs_eval}")
    print(f"总步数: {total_timesteps:,}")
    # print(f"PPO: lr={learning_rate}, ent={ent_coef}, n_steps={n_steps}, batch={batch_size}, epochs={n_epochs}")
    print("=" * 60)
    print()

    # === 并行环境 ===
    env = DummyVecEnv([make_env(w_hurt, w_hit, w_idle, max_steps) for _ in range(n_envs_train)])
    eval_env = DummyVecEnv([make_env(w_hurt, w_hit, w_idle, max_steps) for _ in range(n_envs_eval)])

    # === 模型 ===
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=1e-4,
        n_steps=1024,
        batch_size=256,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.05,
        vf_coef=0.5,
        max_grad_norm=0.5,
        tensorboard_log="./tensorboard_logs/env_dash/",
        verbose=1
    )

    # === 保存目录 ===
    os.makedirs("models/env_dash/best", exist_ok=True)
    os.makedirs("models/checkpoints_env_dash", exist_ok=True)
    os.makedirs("logs/env_dash", exist_ok=True)

    # 每 100k 总步数保存一次 checkpoint
    checkpoint_cb = CheckpointCallback(
        save_freq=100_000 // n_envs_train,
        save_path="./models/checkpoints_env_dash/",
        name_prefix="ppo_dash"
    )

    # 每 25k 总步数评估一次，保存 best model
    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path="./models/env_dash/best/",
        log_path="./logs/env_dash/",
        eval_freq=25_000 // n_envs_train,
        n_eval_episodes=10,
        deterministic=True,
        render=False
    )

    print("开始训练... (Ctrl+C 可中断，会保存 final)")
    print()

    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=[checkpoint_cb, eval_cb],
            progress_bar=True
        )
    except KeyboardInterrupt:
        print("\n训练被用户中断，准备保存 final...")

    # === 保存最终模型 ===
    final_path = "models/env_dash/ppo_final"
    model.save(final_path)
    print(f"\n已保存 final 模型: {final_path}")

    env.close()
    eval_env.close()


if __name__ == "__main__":
    train()
