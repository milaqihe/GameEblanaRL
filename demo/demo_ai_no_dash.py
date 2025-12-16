"""
Boss Fight - AI Demo (No Dash版本)

用于可视化基于 boss_fight_env_matched.py 训练的模型
观测空间：21维（无dash相关维度）

用法:
    python demo_ai_no_dash.py                    # 人类玩
    python demo_ai_no_dash.py --model best_model.zip  # AI玩
"""

import sys
import argparse
import math
import numpy as np
from pathlib import Path

# 导入游戏框架
from boss_fight_no_dash import *

# 尝试导入SB3
try:
    from stable_baselines3 import PPO, SAC, DQN, A2C
    SB3_AVAILABLE = True
except ImportError:
    SB3_AVAILABLE = False
    print("⚠ Warning: stable-baselines3 not installed")
    print("  AI mode requires: pip install stable-baselines3")


class AIController:
    """AI控制器 - 将RL观测转换为动作（21维观测空间）"""
    def __init__(self, model_path=None):
        self.model = None
        if model_path and SB3_AVAILABLE:
            self.load_model(model_path)
    
    def load_model(self, model_path):
        """加载SB3模型"""
        model_path = Path(model_path)
        
        if not model_path.exists():
            print(f"✗ Model not found: {model_path}")
            return False
        
        # 尝试不同的SB3算法
        for algo_class in [PPO, SAC, DQN, A2C]:
            try:
                self.model = algo_class.load(str(model_path))
                print(f"✓ Loaded {algo_class.__name__} model: {model_path.name}")
                return True
            except:
                continue
        
        print(f"✗ Failed to load model: {model_path}")
        return False
    
    def get_observation(self, game):
        """从游戏状态生成RL环境的观测（21维，无dash）"""
        obs = np.zeros(21, dtype=np.float32)
        
        player = game.player
        boss = game.boss
        
        # 玩家 [0-4]
        obs[0] = player.x / SCREEN_WIDTH
        obs[1] = player.y / SCREEN_HEIGHT
        obs[2] = player.hp / player.max_hp
        obs[3] = 1.0 if player.attack_cooldown <= 0 else 0.0
        obs[4] = 1.0 if player.invulnerable_time > 0 else 0.0
        
        # Boss [5-10]
        obs[5] = boss.x / SCREEN_WIDTH
        obs[6] = boss.y / SCREEN_HEIGHT
        obs[7] = boss.hp / boss.max_hp
        obs[8] = 1.0 if boss.attack_cooldown <= 0 else 0.0
        obs[9] = len(boss.projectiles) / 20.0
        obs[10] = float(boss.phase - 1)
        
        # 距离和方向 [11-13]
        dx = boss.x - player.x
        dy = boss.y - player.y
        distance = math.sqrt(dx*dx + dy*dy)
        
        obs[11] = min(distance / 400.0, 1.0)
        angle = math.atan2(dy, dx)
        obs[12] = (angle + math.pi) / (2 * math.pi)
        
        # 攻击范围内
        attack_range = player.attack_range + max(player.width, player.height)//2 + max(boss.width, boss.height)//2
        obs[13] = 1.0 if distance <= attack_range else 0.0
        
        # 最近的3个弹幕 [14-19]
        closest_projectiles = self._get_closest_projectiles(boss.projectiles, player, 3)
        for i, proj in enumerate(closest_projectiles):
            base_idx = 14 + i * 2
            if proj is not None:
                pdx = proj.x - player.x
                pdy = proj.y - player.y
                proj_dist = math.sqrt(pdx*pdx + pdy*pdy)
                obs[base_idx] = min(proj_dist / 400.0, 1.0)
                obs[base_idx + 1] = (math.atan2(pdy, pdx) + math.pi) / (2 * math.pi)
        
        # 转场状态 [20]
        in_transition = (boss.phase_2_triggered and 
                        boss.animation_mgr.phase2_transition_state == 1)
        obs[20] = 1.0 if in_transition else 0.0
        
        # 注意：无dash相关的观测维度 [21-23]
        
        return obs
    
    def _get_closest_projectiles(self, projectiles, player, n):
        """获取最近的n个弹幕"""
        if not projectiles:
            return [None] * n
        
        projectiles_with_dist = []
        for proj in projectiles:
            dx = proj.x - player.x
            dy = proj.y - player.y
            dist = math.sqrt(dx*dx + dy*dy)
            projectiles_with_dist.append((dist, proj))
        
        projectiles_with_dist.sort(key=lambda x: x[0])
        
        result = [proj for _, proj in projectiles_with_dist[:n]]
        while len(result) < n:
            result.append(None)
        
        return result
    
    def predict(self, game):
        """预测动作（返回动作索引）"""
        if self.model is None:
            return 0
        
        obs = self.get_observation(game)
        action, _ = self.model.predict(obs, deterministic=True)
        return int(action)


class BossFightGameAI(BossFightGame):
    """带AI控制的游戏类"""
    def __init__(self, ai_controller=None):
        super().__init__()
        self.ai_controller = ai_controller
    
    def handle_input(self, dt):
        """处理输入 - 人类或AI"""
        if self.ai_controller and self.ai_controller.model:
            # AI模式
            action = self.ai_controller.predict(self)
            
            # 0: 无操作, 1: W, 2: S, 3: A, 4: D, 5: J
            dx, dy = 0, 0
            press_j = False
            
            if action == 1:
                dy = -1
            elif action == 2:
                dy = 1
            elif action == 3:
                dx = -1
            elif action == 4:
                dx = 1
            elif action == 5:
                press_j = True
            
            self.player.move(dx, dy, dt)
            
            if press_j:
                attack_info = self.player.attack(self.boss)
                if attack_info:
                    effect = AttackEffect(
                        attack_info['start_x'],
                        attack_info['start_y'],
                        attack_info['end_x'],
                        attack_info['end_y'],
                        image=self.attack_effect_image
                    )
                    self.attack_effects.append(effect)
        else:
            # 人类模式
            super().handle_input(dt)
    
    def draw_ui(self):
        """绘制UI - 添加AI模式标识"""
        super().draw_ui()
        
        # AI模式标识
        if self.ai_controller and self.ai_controller.model:
            mode_text = "🤖 AI MODE (21-dim)"
            mode_color = (255, 215, 0)
            
            text = self.font_medium.render(mode_text, True, mode_color)
            text_rect = text.get_rect()
            text_rect.topright = (SCREEN_WIDTH - 10, 10)
            self.screen.blit(text, text_rect)


def main():
    parser = argparse.ArgumentParser(description='Boss Fight AI Demo (No Dash)')
    parser.add_argument('--model', type=str, default=None,
                       help='Path to trained model (.zip for SB3)')
    
    args = parser.parse_args()
    
    # 创建AI控制器
    ai_controller = None
    if args.model:
        if not SB3_AVAILABLE:
            print("✗ Error: stable-baselines3 not installed")
            print("  Install with: pip install stable-baselines3")
            sys.exit(1)
        
        ai_controller = AIController(args.model)
        
        if not ai_controller.model:
            print("⚠ Failed to load model, switching to human mode")
            ai_controller = None
    
    # 打印模式
    print("=" * 60)
    if ai_controller and ai_controller.model:
        print("🤖 AI Mode - Watching AI play")
        print("  The AI is controlling the player")
        print("  Observation: 21-dim (No Dash)")
    else:
        print("🎮 Human Mode - WASD to move, J to attack")
        print("  Boss has NO dash ability")
    print("  ESC to quit, R to restart")
    print("=" * 60)
    
    # 运行游戏
    game = BossFightGameAI(ai_controller)
    game.run()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        input("\nPress Enter to exit...")
