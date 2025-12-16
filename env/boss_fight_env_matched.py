"""
Boss Fight Environment - 匹配Demo版本 + v4奖励函数

完整修复版本:
- 保留 env_matched 的游戏参数
- 使用 v4 的奖励函数结构
- 包含所有必需的方法
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pygame
import math
from enum import Enum
from dataclasses import dataclass

SCREEN_WIDTH = 1280
SCREEN_HEIGHT = 800
FPS = 60

WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED = (255, 0, 0)
GREEN = (0, 255, 0)
BLUE = (0, 0, 255)
PURPLE = (128, 0, 128)
YELLOW = (255, 255, 0)
ORANGE = (255, 165, 0)
CYAN = (0, 255, 255)
DARK_RED = (139, 0, 0)

class GameState(Enum):
    PLAYING = 1
    PHASE_TRANSITION = 2
    PLAYER_WIN = 3
    PLAYER_LOSE = 4

@dataclass
class Projectile:
    """弹幕类"""
    x: float
    y: float
    vx: float
    vy: float
    damage: float
    radius: float = 8
    
    def update(self, dt):
        self.x += self.vx * dt
        self.y += self.vy * dt
    
    def is_out_of_bounds(self):
        return (self.x < -50 or self.x > SCREEN_WIDTH + 50 or
                self.y < -50 or self.y > SCREEN_HEIGHT + 50)
    
    def collides_with(self, rect):
        """检查是否与矩形碰撞"""
        closest_x = max(rect.left, min(self.x, rect.right))
        closest_y = max(rect.top, min(self.y, rect.bottom))
        
        distance = math.sqrt((self.x - closest_x)**2 + (self.y - closest_y)**2)
        return distance < self.radius
    
    def draw(self, screen):
        pygame.draw.circle(screen, ORANGE, (int(self.x), int(self.y)), int(self.radius))

class Player:
    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.width = 100
        self.height = 100
        self.speed = 300
        self.max_hp = 100
        self.hp = self.max_hp
        self.attack_damage = 20
        self.attack_range = 75
        self.attack_cooldown = 0
        self.attack_cooldown_time = 1.0
        self.invulnerable_time = 0
        self.invulnerable_duration = 0.5
        self.is_attacking = False
        self.attack_flash_time = 0
    
    def move(self, dx, dy, dt):
        length = math.sqrt(dx*dx + dy*dy)
        if length > 0:
            dx /= length
            dy /= length
        
        self.x += dx * self.speed * dt
        self.y += dy * self.speed * dt
        
        self.x = max(self.width//2, min(SCREEN_WIDTH - self.width//2, self.x))
        self.y = max(self.height//2, min(SCREEN_HEIGHT - self.height//2, self.y))
    
    def attack(self):
        if self.attack_cooldown <= 0:
            self.attack_cooldown = self.attack_cooldown_time
            self.is_attacking = True
            self.attack_flash_time = 0.2
            return True
        return False
    
    def take_damage(self, damage):
        if self.invulnerable_time > 0:
            return 0
        
        self.hp -= damage
        self.hp = max(0, self.hp)
        self.invulnerable_time = self.invulnerable_duration
        return damage
    
    def update(self, dt):
        if self.attack_cooldown > 0:
            self.attack_cooldown -= dt
        
        if self.invulnerable_time > 0:
            self.invulnerable_time -= dt
        
        if self.attack_flash_time > 0:
            self.attack_flash_time -= dt
        else:
            self.is_attacking = False
    
    def get_rect(self):
        return pygame.Rect(
            self.x - self.width // 2,
            self.y - self.height // 2,
            self.width,
            self.height
        )
    
    def draw(self, screen):
        color = YELLOW if self.is_attacking else BLUE
        
        if self.invulnerable_time > 0 and int(self.invulnerable_time * 20) % 2 == 0:
            color = tuple(c // 2 for c in color)
        
        pygame.draw.rect(screen, color, self.get_rect())
        
        bar_width = 100
        bar_height = 10
        bar_x = self.x - bar_width // 2
        bar_y = self.y - self.height // 2 - 20
        
        pygame.draw.rect(screen, DARK_RED, (bar_x, bar_y, bar_width, bar_height))
        hp_ratio = self.hp / self.max_hp
        pygame.draw.rect(screen, GREEN, (bar_x, bar_y, bar_width * hp_ratio, bar_height))
        pygame.draw.rect(screen, WHITE, (bar_x, bar_y, bar_width, bar_height), 2)


class Boss:
    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.width = 150
        self.height = 150
        
        self.max_hp = 260
        self.hp = self.max_hp
        self.display_hp = self.max_hp
        self.collision_damage = 15
        self.projectile_damage = 10
        
        self.move_speed = 100
        self.projectile_speed = 220
        self.attack_cooldown_time = 2.35
        self.projectiles_per_attack = 3
        self.spread_angle = math.pi / 2
        
        self.hit_flash = 0
        self.attack_cooldown = 0
        self.projectiles = []
        
        self.phase = 1
        self.phase_2_triggered = False
        self.transition_timer = 0
        self.transition_duration = 3.0
        
        self.base_move_speed = self.move_speed
        self.base_attack_cooldown = self.attack_cooldown_time
        self.base_projectile_speed = self.projectile_speed
        
        self.preferred_distance = 200
        self.chase_threshold = 300
    
    def take_damage(self, damage):
        self.hp -= damage
        self.hit_flash = 0.2
        
        if self.phase == 1 and self.hp <= 0 and not self.phase_2_triggered:
            self.hp = 0
            self.start_phase_2_transition()
        
        if self.phase == 2:
            self.hp = max(0, self.hp)
        
        return damage
    
    def start_phase_2_transition(self):
        """开始Phase 2转场"""
        self.phase_2_triggered = True
        self.transition_timer = 0
        self.shoot_circular_barrage()
    
    def update_transition(self, dt):
        """更新转场状态"""
        self.transition_timer += dt
        
        if self.transition_timer >= self.transition_duration:
            self.enter_phase_2()
            return True
        return False
    
    def enter_phase_2(self):
        """进入Phase 2战斗"""
        self.phase = 2
        
        self.hp = self.max_hp
        self.display_hp = self.max_hp
        
        self.move_speed = self.base_move_speed * 1.1
        self.attack_cooldown_time = self.base_attack_cooldown * 1
        self.spread_angle = math.pi * 2 / 3
        self.projectile_speed = self.base_projectile_speed * 1.15
        self.projectiles_per_attack = 5
    
    def update(self, dt, player, in_transition):
        """更新Boss状态"""
        if self.hit_flash > 0:
            self.hit_flash -= dt
        
        if self.hp <= 0:
            self.display_hp = 0
        elif self.display_hp > self.hp:
            self.display_hp -= dt * 100
            self.display_hp = max(self.hp, self.display_hp)
        
        if in_transition:
            self.update_projectiles(dt, player)
            return
        
        if self.attack_cooldown > 0:
            self.attack_cooldown -= dt
        
        self._ai_move(player, dt)
        
        if self.attack_cooldown <= 0:
            self._shoot_projectiles(player)
            self.attack_cooldown = self.attack_cooldown_time
        
        self.update_projectiles(dt, player)
    
    def update_projectiles(self, dt, player):
        """单独更新弹幕（转场时也调用）"""
        for projectile in self.projectiles[:]:
            projectile.update(dt)
            if projectile.is_out_of_bounds():
                self.projectiles.remove(projectile)
    
    def _ai_move(self, player, dt):
        """Boss AI移动逻辑"""
        dx = player.x - self.x
        dy = player.y - self.y
        distance = math.sqrt(dx*dx + dy*dy)
        
        if distance < 0.1:
            return
        
        dx /= distance
        dy /= distance
        
        if distance > self.chase_threshold:
            self.x += dx * self.move_speed * dt
            self.y += dy * self.move_speed * dt
        elif distance < self.preferred_distance * 0.7:
            self.x -= dx * self.move_speed * 0.6 * dt
            self.y -= dy * self.move_speed * 0.6 * dt
        else:
            perp_dx = -dy
            perp_dy = dx
            self.x += perp_dx * self.move_speed * 0.5 * dt
            self.y += perp_dy * self.move_speed * 0.5 * dt
        
        self.x = max(self.width//2, min(SCREEN_WIDTH - self.width//2, self.x))
        self.y = max(self.height//2, min(SCREEN_HEIGHT - self.height//2, self.y))
    
    def _shoot_projectiles(self, player):
        """发射扇形弹幕"""
        dx = player.x - self.x
        dy = player.y - self.y
        angle_to_player = math.atan2(dy, dx)
        
        for i in range(self.projectiles_per_attack):
            if self.projectiles_per_attack == 1:
                angle = angle_to_player
            else:
                angle = angle_to_player - self.spread_angle/2 + self.spread_angle * i / (self.projectiles_per_attack - 1)
            
            vx = math.cos(angle) * self.projectile_speed
            vy = math.sin(angle) * self.projectile_speed
            
            projectile = Projectile(
                x=self.x,
                y=self.y,
                vx=vx,
                vy=vy,
                damage=self.projectile_damage
            )
            self.projectiles.append(projectile)
    
    def shoot_circular_barrage(self):
        """360度弹幕（转场时发射）"""
        num_bullets = 16
        for i in range(num_bullets):
            angle = (2 * math.pi * i) / num_bullets
            
            vx = math.cos(angle) * self.projectile_speed * 0.8
            vy = math.sin(angle) * self.projectile_speed * 0.8
            
            projectile = Projectile(
                x=self.x,
                y=self.y,
                vx=vx,
                vy=vy,
                damage=self.projectile_damage * 0.7
            )
            self.projectiles.append(projectile)
    
    def get_rect(self):
        return pygame.Rect(
            self.x - self.width // 2,
            self.y - self.height // 2,
            self.width,
            self.height
        )
    
    def draw(self, screen):
        color = RED
        
        if self.hit_flash > 0:
            color = (255, 100, 100)
        
        pygame.draw.rect(screen, color, self.get_rect())
        
        bar_width = 150
        bar_height = 15
        bar_x = self.x - bar_width // 2
        bar_y = self.y - self.height // 2 - 30
        
        pygame.draw.rect(screen, DARK_RED, (bar_x, bar_y, bar_width, bar_height))
        hp_ratio = self.display_hp / self.max_hp
        pygame.draw.rect(screen, GREEN, (bar_x, bar_y, bar_width * hp_ratio, bar_height))
        pygame.draw.rect(screen, WHITE, (bar_x, bar_y, bar_width, bar_height), 2)
        
        for proj in self.projectiles:
            proj.draw(screen)


class BossFightEnv(gym.Env):
    metadata = {'render_modes': ['human', 'rgb_array'], 'render_fps': FPS}
    
    def __init__(self, render_mode=None, max_steps=7200,
                 w_hurt=0.8, w_hit=0.8, w_idle=-0.0001):
        
        super().__init__()
        
        self.render_mode = render_mode
        self.max_steps = max_steps
        
        # v4风格奖励权重
        self.w_hurt = w_hurt
        self.w_hit = w_hit
        self.w_idle = w_idle
        
        self.action_space = spaces.Discrete(6)
        
        self.observation_space = spaces.Box(
            low=0, high=1, shape=(21,), dtype=np.float32
        )
        
        if render_mode == 'human':
            pygame.init()
            self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
            pygame.display.set_caption("Boss Fight - Matched Demo")
            self.clock = pygame.time.Clock()
        elif render_mode == 'rgb_array':
            pygame.init()
            self.screen = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT))
        else:
            self.screen = None
            self.clock = None
        
        self.player = None
        self.boss = None
        self.state = GameState.PLAYING
        self.steps = 0
        self.episode_start_time = 0
        self._phase_2_reward_given = False
    
    def _get_obs(self):
        obs = np.zeros(21, dtype=np.float32)
        
        # 玩家 [0-4]
        obs[0] = self.player.x / SCREEN_WIDTH
        obs[1] = self.player.y / SCREEN_HEIGHT
        obs[2] = self.player.hp / self.player.max_hp
        obs[3] = 1.0 if self.player.attack_cooldown <= 0 else 0.0
        obs[4] = 1.0 if self.player.invulnerable_time > 0 else 0.0
        
        # Boss [5-10]
        obs[5] = self.boss.x / SCREEN_WIDTH
        obs[6] = self.boss.y / SCREEN_HEIGHT
        obs[7] = self.boss.hp / self.boss.max_hp
        obs[8] = 1.0 if self.boss.attack_cooldown <= 0 else 0.0
        obs[9] = len(self.boss.projectiles) / 20.0
        obs[10] = float(self.boss.phase - 1)
        
        # 距离和方向 [11-13]
        dx = self.boss.x - self.player.x
        dy = self.boss.y - self.player.y
        distance = math.sqrt(dx*dx + dy*dy)
        
        obs[11] = min(distance / 400.0, 1.0)
        angle = math.atan2(dy, dx)
        obs[12] = (angle + math.pi) / (2 * math.pi)
        obs[13] = 1.0 if distance <= self.player.attack_range + max(self.player.width, self.player.height)//2 + max(self.boss.width, self.boss.height)//2 else 0.0
        
        # 最近的3个弹幕 [14-19]
        closest_projectiles = self._get_closest_projectiles(3)
        for i, proj in enumerate(closest_projectiles):
            base_idx = 14 + i * 2
            if proj is not None:
                pdx = proj.x - self.player.x
                pdy = proj.y - self.player.y
                proj_dist = math.sqrt(pdx*pdx + pdy*pdy)
                obs[base_idx] = min(proj_dist / 400.0, 1.0)
                obs[base_idx + 1] = (math.atan2(pdy, pdx) + math.pi) / (2 * math.pi)
        
        # 转场状态 [20]
        obs[20] = 1.0 if self.state == GameState.PHASE_TRANSITION else 0.0
        
        return obs
    
    def _get_closest_projectiles(self, n):
        """获取最近的n个弹幕"""
        if not self.boss.projectiles:
            return [None] * n
        
        projectiles_with_dist = []
        for proj in self.boss.projectiles:
            dx = proj.x - self.player.x
            dy = proj.y - self.player.y
            dist = math.sqrt(dx*dx + dy*dy)
            projectiles_with_dist.append((dist, proj))
        
        projectiles_with_dist.sort(key=lambda x: x[0])
        
        result = [proj for _, proj in projectiles_with_dist[:n]]
        while len(result) < n:
            result.append(None)
        
        return result
    
    def _get_info(self):
        return {
            'player_hp': self.player.hp,
            'boss_hp': self.boss.hp,
            'boss_phase': self.boss.phase,
            'in_transition': self.state == GameState.PHASE_TRANSITION,
            'steps': self.steps,
            'projectile_count': len(self.boss.projectiles)
        }
    
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        self.player = Player(200, SCREEN_HEIGHT // 2)
        self.boss = Boss(SCREEN_WIDTH - 300, SCREEN_HEIGHT // 2)
        
        self.state = GameState.PLAYING
        self.steps = 0
        self.episode_start_time = 0
        self._phase_2_reward_given = False
        
        observation = self._get_obs()
        info = self._get_info()
        
        return observation, info
    
    def step(self, action):
        dt = 1.0 / FPS
        
        # v4风格：记录交互状态
        hurt_this_step = False
        hit_this_step = False
        
        prev_player_hp = self.player.hp
        prev_boss_hp = self.boss.hp
        
        # 执行动作
        self._apply_action(action, dt)
        
        # 更新实体
        self.player.update(dt)
        
        # 检查转场状态
        in_transition = False
        if self.state == GameState.PHASE_TRANSITION:
            in_transition = True
            if self.boss.update_transition(dt):
                self.state = GameState.PLAYING
                in_transition = False
        
        self.boss.update(dt, self.player, in_transition)
        
        # 碰撞检测
        self._check_collisions()
        
        # 检查交互
        if self.player.hp < prev_player_hp:
            hurt_this_step = True
        if self.boss.hp < prev_boss_hp:
            hit_this_step = True
        
        # 检查游戏结束
        terminated = False
        if self.player.hp <= 0:
            self.state = GameState.PLAYER_LOSE
            terminated = True
        elif self.boss.hp <= 0 and self.boss.phase == 2:
            self.state = GameState.PLAYER_WIN
            terminated = True
        
        # 检查Phase转场
        if self.boss.phase_2_triggered and self.state == GameState.PLAYING and self.boss.phase == 1:
            self.state = GameState.PHASE_TRANSITION
        
        self.steps += 1
        truncated = self.steps >= self.max_steps
        
        # v4风格奖励函数
        reward = self._calculate_reward(hurt_this_step, hit_this_step, terminated)
        
        observation = self._get_obs()
        info = self._get_info()
        
        return observation, reward, terminated, truncated, info
    
    def _apply_action(self, action, dt):
        """应用动作"""
        dx, dy = 0, 0
        
        if action == 1:
            dy = -1
        elif action == 2:
            dy = 1
        elif action == 3:
            dx = -1
        elif action == 4:
            dx = 1
        elif action == 5:
            if self.player.attack():
                dx_to_boss = self.boss.x - self.player.x
                dy_to_boss = self.boss.y - self.player.y
                distance = math.sqrt(dx_to_boss*dx_to_boss + dy_to_boss*dy_to_boss)
                
                if distance <= self.player.attack_range + max(self.player.width, self.player.height)//2 + max(self.boss.width, self.boss.height)//2:
                    self.boss.take_damage(self.player.attack_damage)
        
        self.player.move(dx, dy, dt)
    
    def _check_collisions(self):
        """碰撞检测"""
        player_rect = self.player.get_rect()
        
        # 弹幕碰撞
        for proj in self.boss.projectiles[:]:
            if proj.collides_with(player_rect):
                self.player.take_damage(proj.damage)
                self.boss.projectiles.remove(proj)
        
        # Boss碰撞
        boss_rect = self.boss.get_rect()
        if player_rect.colliderect(boss_rect):
            self.player.take_damage(self.boss.collision_damage)
    
    def _calculate_reward(self, hurt, hit, terminated):
        """
        v4风格奖励函数
        """
        reward = 0.0
        
        # 1. 受伤惩罚
        if hurt:
            reward -= self.w_hurt
        
        # 2. 命中奖励
        if hit:
            reward += self.w_hit
        
        # 3. 无交互微小惩罚
        if not (hurt or hit):
            reward += self.w_idle
        
        # 4. Phase 2 进入奖励
        if self.boss.phase == 2 and not self._phase_2_reward_given:
            reward += 5.0
            self._phase_2_reward_given = True
        
        # 5. 胜利奖励
        if self.state == GameState.PLAYER_WIN:
            reward += 50.0
            time_elapsed = self.steps - self.episode_start_time
            time_bonus = self.player.hp / 40.0 + 5.0 / (time_elapsed + 1)
            reward += time_bonus
        
        # 6. 失败惩罚
        if self.state == GameState.PLAYER_LOSE:
            boss_hp_ratio = self.boss.hp / self.boss.max_hp
            reward -= boss_hp_ratio * 5.0
        
        return reward
    
    def render(self):
        if self.render_mode is None:
            return
        
        if self.screen is None:
            return
        
        self.screen.fill((20, 20, 40))
        
        self.player.draw(self.screen)
        self.boss.draw(self.screen)
        
        if pygame.font.get_init():
            font = pygame.font.Font(None, 24)
            texts = [
                f"Steps: {self.steps}/{self.max_steps}",
                f"Phase: {self.boss.phase}",
                f"Projectiles: {len(self.boss.projectiles)}",
            ]
            
            if self.state == GameState.PHASE_TRANSITION:
                texts.append(f"TRANSITION: {self.boss.transition_timer:.1f}/{self.boss.transition_duration}")
            
            y = 10
            for text_str in texts:
                text = font.render(text_str, True, WHITE)
                self.screen.blit(text, (10, y))
                y += 25
        
        if self.render_mode == 'human':
            pygame.display.flip()
            self.clock.tick(FPS)
        elif self.render_mode == 'rgb_array':
            return np.transpose(
                np.array(pygame.surfarray.pixels3d(self.screen)), axes=(1, 0, 2)
            )
    
    def close(self):
        if self.screen is not None:
            pygame.quit()
            self.screen = None


if __name__ == "__main__":
    env = BossFightEnv()
    obs, info = env.reset()
    
    print("=" * 60)
    print("Boss Fight Training Environment - Fixed Version")
    print("=" * 60)
    print(f"Observation space: {env.observation_space.shape}")
    print(f"Action space: {env.action_space.n}")
    print()
    print("Reward Weights (v4 style):")
    print(f"  w_hurt: {env.w_hurt}")
    print(f"  w_hit: {env.w_hit}")
    print(f"  w_idle: {env.w_idle}")
    print()
    print("Boss Parameters:")
    print(f"  Max HP: {env.boss.max_hp} × 2 phases = 520 total damage")
    print(f"  Phase 1: {env.boss.projectiles_per_attack} bullets, {math.degrees(env.boss.spread_angle):.0f}° spread")
    print(f"  Attack CD: {env.boss.attack_cooldown_time}s")
    print(f"  Transition: {env.boss.transition_duration}s")
    print()
    print("Testing random actions...")
    
    total_reward = 0
    for step in range(100):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        
        if terminated or truncated:
            print(f"Episode ended at step {step}")
            print(f"  Final state: {env.state}")
            print(f"  Boss phase: {info['boss_phase']}")
            print(f"  Total reward: {total_reward:.2f}")
            break
    
    env.close()
    print()
    print("Environment test completed!")
