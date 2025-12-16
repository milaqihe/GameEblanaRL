"""
Matched Environment 训练脚本
匹配 Demo 参数 + v4 奖励机制
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

from boss_fight_env_matched import BossFightEnv  # 改用新环境
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback

def make_env(w_hurt, w_hit, w_idle, max_steps=7200):
    """创建环境工厂函数"""
    def _init():
        return BossFightEnv(
            render_mode=None, 
            max_steps=max_steps,  # 7200步 = 120秒，给足学习时间
            w_hurt=w_hurt,
            w_hit=w_hit,
            w_idle=w_idle
        )
    return _init

def test_model(model, w_hurt, w_hit, w_idle, num_episodes=20, max_steps=7200):
    """测试模型性能"""
    test_env = BossFightEnv(
        render_mode=None, 
        max_steps=max_steps,
        w_hurt=w_hurt,
        w_hit=w_hit,
        w_idle=w_idle
    )
    
    wins = 0
    total_damage = 0
    total_hp_lost = 0
    phase_2_reached = 0
    
    for _ in range(num_episodes):
        obs, info = test_env.reset()
        done = False
        initial_hp = info['player_hp']
        max_phase = 1
        
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = test_env.step(action)
            done = terminated or truncated
            
            # 记录最高阶段
            if info['boss_phase'] > max_phase:
                max_phase = info['boss_phase']
        
        boss_damage = test_env.boss.max_hp - info['boss_hp']
        total_damage += boss_damage
        total_hp_lost += (initial_hp - info['player_hp'])
        
        if max_phase >= 2:
            phase_2_reached += 1
        
        if info['boss_hp'] <= 0 and info['boss_phase'] == 2:
            wins += 1
    
    test_env.close()
    
    return {
        'win_rate': (wins / num_episodes) * 100,
        'avg_damage': total_damage / num_episodes,
        'avg_hp_lost': total_hp_lost / num_episodes,
        'phase_2_rate': (phase_2_reached / num_episodes) * 100
    }

def train():
    """主训练函数"""
    # v4 风格的奖励权重
    w_hurt = 0.8
    w_hit = 0.8
    w_idle = -0.0001
    max_steps = 7200  # 120秒，充足的战斗时间
    
    print("=" * 60)
    print("训练配置:")
    print("=" * 60)
    print(f"环境: Boss Fight Env Matched (Demo参数)")
    print(f"Boss HP: 260×2 = 520总伤害")
    print(f"需要攻击: 26刀 (理论最快29秒)")
    print(f"Phase 1: 3发弹幕, 90°扇形, 2.35秒CD")
    print(f"Phase 2: 5发弹幕, 120°扇形, 2.12秒CD, 速度+15%")
    print(f"转场时间: 3秒 (360°弹幕)")
    print(f"单局限制: {max_steps}步 = {max_steps/60:.0f}秒")
    print(f"奖励权重: hurt={w_hurt}, hit={w_hit}, idle={w_idle}")
    print(f"并行环境数: 8")
    print(f"总步数: 10M")
    print("=" * 60)
    print()
    
    # 创建并行环境
    env = DummyVecEnv([make_env(w_hurt, w_hit, w_idle, max_steps) for _ in range(8)])
    eval_env = DummyVecEnv([make_env(w_hurt, w_hit, w_idle, max_steps) for _ in range(2)])
    
    # 创建 PPO 模型
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=1e-4,
        n_steps=512,
        batch_size=128,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.05,  # 鼓励探索
        vf_coef=0.5,
        max_grad_norm=0.5,
        tensorboard_log="./tensorboard_logs/env_matched/",
        verbose=1
    )
    
    # 创建保存目录
    os.makedirs("models/env_matched", exist_ok=True)
    os.makedirs("models/checkpoints_env_matched", exist_ok=True)
    os.makedirs("logs/env_matched", exist_ok=True)
    
    # Checkpoint 回调
    checkpoint_cb = CheckpointCallback(
        save_freq=100000 // 8,  # 每 100k 步保存一次
        save_path="./models/checkpoints_env_matched/",
        name_prefix="ppo_matched"
    )
    
    # 评估回调
    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path="./models/env_matched/",
        log_path="./logs/env_matched/",
        eval_freq=25000 // 8,  # 每 25k 步评估一次
        n_eval_episodes=10,
        deterministic=True,
        render=False
    )
    
    print("开始训练...")
    print("提示: 可随时按 Ctrl+C 中断训练并保存模型")
    print()
    
    try:
        model.learn(
            total_timesteps=10000000,  # 10M 步
            callback=[checkpoint_cb, eval_cb],
            progress_bar=True
        )
    except KeyboardInterrupt:
        print("\n训练被用户中断")
    
    # 保存最终模型
    final_path = "models/env_matched/ppo_final"
    model.save(final_path)
    print(f"\n模型已保存至: {final_path}")
    
    # 关闭环境
    env.close()
    eval_env.close()
    
    # 测试模型
    print("\n" + "=" * 60)
    print("测试最终模型 (20局)...")
    print("=" * 60)
    result = test_model(model, w_hurt, w_hit, w_idle, 20, max_steps)
    print(f"胜率: {result['win_rate']:.1f}%")
    print(f"平均伤害: {result['avg_damage']:.1f}/260 ({result['avg_damage']/260*100:.1f}%)")
    print(f"平均失血: {result['avg_hp_lost']:.1f}/100")
    print(f"进入Phase 2比率: {result['phase_2_rate']:.1f}%")
    print("=" * 60)

if __name__ == "__main__":
    train()
