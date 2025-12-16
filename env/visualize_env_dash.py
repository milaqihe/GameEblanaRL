"""
可视化训练好的模型 (DASH 环境)
支持多个模型文件和性能统计
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import argparse
import time
from boss_fight_env_dash import BossFightEnv
from stable_baselines3 import PPO

def visualize_model(model_path, num_episodes=5, delay=0.0, stats_only=False):
    """
    可视化模型表现
    
    Args:
        model_path: 模型文件路径
        num_episodes: 运行的episode数量
        delay: 每帧之间的延迟(秒)
        stats_only: 是否只显示统计信息不渲染画面
    """
    print("=" * 70)
    print(f"加载模型: {model_path}")
    print("=" * 70)
    
    # 加载模型
    try:
        model = PPO.load(model_path)
        print("✓ 模型加载成功")
    except Exception as e:
        print(f"✗ 模型加载失败: {e}")
        return
    
    # 创建环境 (DASH 配置)
    render_mode = None if stats_only else 'human'
    env = BossFightEnv(
        render_mode=render_mode,
        max_steps=10800,  # DASH: 180秒
        w_hurt=0.8,
        w_hit=0.8,
        w_idle=-0.0001
    )
    
    print(f"✓ 环境创建成功 (render_mode: {render_mode}, DASH环境)")
    print()
    
    # 统计数据
    total_wins = 0
    total_steps = 0
    total_damage_dealt = 0
    total_hp_lost = 0
    phase_2_count = 0
    episode_times = []
    
    print(f"开始运行 {num_episodes} 个 episodes...")
    print("-" * 70)
    
    for episode in range(num_episodes):
        obs, info = env.reset()
        done = False
        episode_reward = 0
        episode_steps = 0
        initial_hp = info['player_hp']
        max_phase_reached = 1
        
        episode_start = time.time()
        
        while not done:
            # 预测动作
            action, _states = model.predict(obs, deterministic=True)
            
            # 执行动作
            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            episode_steps += 1
            done = terminated or truncated
            
            # 记录最高阶段
            if info['boss_phase'] > max_phase_reached:
                max_phase_reached = info['boss_phase']
            
            # 渲染
            if not stats_only:
                env.render()
                if delay > 0:
                    time.sleep(delay)
        
        episode_time = time.time() - episode_start
        episode_times.append(episode_time)
        
        # 收集统计数据
        damage_dealt = env.boss.max_hp - info['boss_hp']
        if max_phase_reached >= 2:
            damage_dealt += env.boss.max_hp  # Phase 1 已击杀
        
        hp_lost = initial_hp - info['player_hp']
        
        total_steps += episode_steps
        total_damage_dealt += damage_dealt
        total_hp_lost += hp_lost
        
        if max_phase_reached >= 2:
            phase_2_count += 1
        
        # 判断胜负
        won = (info['boss_hp'] <= 0 and info['boss_phase'] == 2)
        if won:
            total_wins += 1
        
        # 显示单局信息
        result = "✓ 胜利" if won else "✗ 失败"
        print(f"Episode {episode + 1}/{num_episodes}: {result}")
        print(f"  步数: {episode_steps}/{env.max_steps} ({episode_steps/60:.1f}秒)")
        print(f"  奖励: {episode_reward:.2f}")
        print(f"  玩家HP: {info['player_hp']}/100 (失血 {hp_lost})")
        print(f"  Boss HP: {info['boss_hp']}/{env.boss.max_hp} (Phase {info['boss_phase']})")
        print(f"  造成伤害: {damage_dealt:.0f}/520")
        print(f"  实际时间: {episode_time:.1f}秒")
        print()
    
    env.close()
    
    # 显示总体统计
    print("=" * 70)
    print("总体统计:")
    print("=" * 70)
    print(f"胜率: {total_wins}/{num_episodes} ({total_wins/num_episodes*100:.1f}%)")
    print(f"进入Phase 2率: {phase_2_count}/{num_episodes} ({phase_2_count/num_episodes*100:.1f}%)")
    print(f"平均步数: {total_steps/num_episodes:.0f} ({total_steps/num_episodes/60:.1f}秒)")
    print(f"平均伤害: {total_damage_dealt/num_episodes:.0f}/520 ({total_damage_dealt/num_episodes/520*100:.1f}%)")
    print(f"平均失血: {total_hp_lost/num_episodes:.1f}/100")
    print(f"平均实际耗时: {sum(episode_times)/len(episode_times):.1f}秒")
    print("=" * 70)

def compare_models(model_paths, num_episodes=10):
    """
    比较多个模型的性能
    
    Args:
        model_paths: 模型文件路径列表
        num_episodes: 每个模型测试的episode数量
    """
    print("=" * 70)
    print(f"模型性能对比 (每个模型测试 {num_episodes} episodes)")
    print("=" * 70)
    print()
    
    results = []
    
    for model_path in model_paths:
        print(f"测试模型: {model_path}")
        
        try:
            model = PPO.load(model_path)
        except Exception as e:
            print(f"  ✗ 加载失败: {e}")
            print()
            continue
        
        env = BossFightEnv(
            render_mode=None,
            max_steps=10800,  # DASH: 180秒
            w_hurt=0.8,
            w_hit=0.8,
            w_idle=-0.0001
        )
        
        wins = 0
        total_damage = 0
        total_hp_lost = 0
        total_steps = 0
        phase_2_count = 0
        
        for _ in range(num_episodes):
            obs, info = env.reset()
            done = False
            initial_hp = info['player_hp']
            episode_steps = 0
            max_phase = 1
            
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                episode_steps += 1
                done = terminated or truncated
                
                if info['boss_phase'] > max_phase:
                    max_phase = info['boss_phase']
            
            damage = env.boss.max_hp - info['boss_hp']
            if max_phase >= 2:
                damage += env.boss.max_hp
            
            total_damage += damage
            total_hp_lost += (initial_hp - info['player_hp'])
            total_steps += episode_steps
            
            if max_phase >= 2:
                phase_2_count += 1
            
            if info['boss_hp'] <= 0 and info['boss_phase'] == 2:
                wins += 1
        
        env.close()
        
        result = {
            'model': os.path.basename(model_path),
            'win_rate': wins / num_episodes * 100,
            'phase_2_rate': phase_2_count / num_episodes * 100,
            'avg_damage': total_damage / num_episodes,
            'avg_hp_lost': total_hp_lost / num_episodes,
            'avg_steps': total_steps / num_episodes
        }
        results.append(result)
        
        print(f"  ✓ 胜率: {result['win_rate']:.1f}%")
        print(f"  ✓ Phase 2率: {result['phase_2_rate']:.1f}%")
        print(f"  ✓ 平均伤害: {result['avg_damage']:.0f}/520")
        print(f"  ✓ 平均失血: {result['avg_hp_lost']:.1f}/100")
        print(f"  ✓ 平均步数: {result['avg_steps']:.0f}")
        print()
    
    if len(results) > 1:
        print("=" * 70)
        print("对比总结:")
        print("=" * 70)
        
        # 按胜率排序
        results.sort(key=lambda x: x['win_rate'], reverse=True)
        
        print(f"{'模型':<30} {'胜率':<10} {'P2率':<10} {'伤害':<12} {'失血':<10}")
        print("-" * 70)
        for r in results:
            print(f"{r['model']:<30} {r['win_rate']:>6.1f}%  {r['phase_2_rate']:>6.1f}%  "
                  f"{r['avg_damage']:>6.0f}/520  {r['avg_hp_lost']:>6.1f}/100")
        print("=" * 70)

def main():
    parser = argparse.ArgumentParser(description='可视化Boss Fight训练模型 (DASH环境)')
    parser.add_argument('--model', type=str, default='../models/env_dash/best/best_model.zip',
                        help='模型文件路径 (默认: ../models/env_dash/best/best_model.zip)')
    parser.add_argument('--episodes', type=int, default=5,
                        help='运行的episode数量 (默认: 5)')
    parser.add_argument('--delay', type=float, default=0.0,
                        help='每帧延迟(秒) (默认: 0.0)')
    parser.add_argument('--stats-only', action='store_true',
                        help='只显示统计信息，不渲染画面')
    parser.add_argument('--compare', nargs='+', type=str,
                        help='比较多个模型，例如: --compare model1.zip model2.zip')
    
    args = parser.parse_args()
    
    if args.compare:
        # 比较模式
        compare_models(args.compare, args.episodes)
    else:
        # 单模型可视化
        visualize_model(args.model, args.episodes, args.delay, args.stats_only)

if __name__ == "__main__":
    main()
