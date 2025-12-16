"""
Boss Fight Environment - 连续奖励版本

关键改进:
- 奖励与实际伤害量挂钩（连续奖励，而非布尔）
- 失败惩罚基于总剩余血量（自动区分 Phase 1/2）
- 更合理的风险/收益比，鼓励学习闪避

奖励结构:
  每步: k_b * (damage_to_boss/260) - k_p * (damage_to_player/100) + w_idle
  其中 k_b=9, k_p=12
  → 打中一次(20伤害) ≈ +0.69
  → 吃一发子弹(10伤害) ≈ -1.2
  → 换血不划算，必须学会躲避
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
        self.attack_range = 80
        self.attack_cooldown = 0
        self.attack_cooldown_time = 1.0
        self.invulnerable_time = 0
        self.invulnerable_duration = 0.3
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

        # Dash (冲刺) 机制参数
        # 状态: 0 MOVE, 1 WINDUP(前摇), 2 DASH, 3 RECOVER(后摇)
        self.dash_state = 0
        self.dash_pressure = 0.0  # 被连打后的“冲刺冲动值” [0,1]
        self.dash_pressure_decay = 0.25  # 每秒衰减
        self.dash_hit_gain = 0.35  # 每次被玩家打中增加多少 pressure
        self.dash_proximity_gain = 0.35  # 近距离每秒额外增加多少 pressure
        self.dash_dist_threshold = 280  # 从 190 提升到 280，让远距离也能触发
        self.dash_min_pressure = 0.10  # 低于这个 pressure 不触发

        self.dash_windup_time = 1.2
        self.dash_time = 0.25
        self.dash_recover_time = 0.35
        self.dash_distance = 380  # 位移距离（视觉更好看）
        self.dash_speed = self.dash_distance / max(1e-6, self.dash_time)
        self.dash_cooldown_time = 2.0   
        self.dash_cooldown = 0.0

        self._dash_timer = 0.0
        self._dash_dir_x = 1.0
        self._dash_dir_y = 0.0

        self.rng = None  # 由环境注入的随机数生成器（可复现）

    

    def set_rng(self, rng):
        """由环境注入 Gymnasium 的随机数生成器，以保证可复现"""
        self.rng = rng

    def on_hit_by_player(self):
        """玩家打中 Boss 时调用，用于累积 dash_pressure"""
        self.dash_pressure = float(min(1.0, self.dash_pressure + self.dash_hit_gain))

    def get_dash_obs(self):
        """返回 (dash_state_norm, dash_timer_ratio, dash_dir_angle_norm) 都在 [0,1]"""
        dash_state_norm = float(self.dash_state) / 3.0

        if self.dash_state == 1:
            denom = max(1e-6, self.dash_windup_time)
        elif self.dash_state == 2:
            denom = max(1e-6, self.dash_time)
        elif self.dash_state == 3:
            denom = max(1e-6, self.dash_recover_time)
        else:
            denom = 1.0

        dash_t = float(np.clip(self._dash_timer / denom, 0.0, 1.0)) if self.dash_state != 0 else 0.0

        if self.dash_state in (1, 2, 3):
            angle = math.atan2(self._dash_dir_y, self._dash_dir_x)
            dash_dir = float((angle + math.pi) / (2 * math.pi))
        else:
            dash_dir = 0.0

        return dash_state_norm, dash_t, dash_dir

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
        """更新Boss状态（包含 Dash 状态机，且与弹幕互斥）"""
        if self.hit_flash > 0:
            self.hit_flash -= dt

        if self.hp <= 0:
            self.display_hp = 0
        elif self.display_hp > self.hp:
            self.display_hp -= dt * 100
            self.display_hp = max(self.hp, self.display_hp)

        # 冷却
        if self.attack_cooldown > 0:
            self.attack_cooldown -= dt
        if self.dash_cooldown > 0:
            self.dash_cooldown -= dt

        # 转场时：不移动、不出新招，但弹幕继续飞
        if in_transition:
            self.update_projectiles(dt, player)
            return

        # dash_pressure 自然衰减
        self.dash_pressure = float(max(0.0, self.dash_pressure - self.dash_pressure_decay * dt))

        # 近距离额外累积（让触发更“积极”）
        dxp = player.x - self.x
        dyp = player.y - self.y
        dist = math.sqrt(dxp * dxp + dyp * dyp)
        if dist < self.dash_dist_threshold:
            self.dash_pressure = float(min(1.0, self.dash_pressure + self.dash_proximity_gain * dt))

        # --- Dash 状态机 ---
        if self.dash_state == 1:
            # WINDUP 前摇：锁方向，不制导
            self._dash_timer -= dt

            # 小幅后撤，让“要冲了”更明显（可选）
            self.x -= self._dash_dir_x * self.move_speed * 0.15 * dt
            self.y -= self._dash_dir_y * self.move_speed * 0.15 * dt

            if self._dash_timer <= 0:
                self.dash_state = 2
                self._dash_timer = self.dash_time

        elif self.dash_state == 2:
            # DASH 冲刺：大位移、高速度
            self._dash_timer -= dt
            self.x += self._dash_dir_x * self.dash_speed * dt
            self.y += self._dash_dir_y * self.dash_speed * dt

            # 限制在屏幕范围内（避免冲出去）
            margin = 10
            self.x = float(np.clip(self.x, margin, SCREEN_WIDTH - margin))
            self.y = float(np.clip(self.y, margin, SCREEN_HEIGHT - margin))

            if self._dash_timer <= 0:
                self.dash_state = 3
                self._dash_timer = self.dash_recover_time

        elif self.dash_state == 3:
            # RECOVER 后摇：短暂硬直/缓速
            self._dash_timer -= dt
            if self._dash_timer <= 0:
                self.dash_state = 0
                self.dash_cooldown = self.dash_cooldown_time

        else:
            # MOVE：常规移动逻辑
            self._ai_move(player, dt)

            # 检查是否碰到边界（任意一边）
            margin = 50
            at_boundary = (
                self.x < margin or 
                self.x > SCREEN_WIDTH - margin or 
                self.y < margin or 
                self.y > SCREEN_HEIGHT - margin
            )
            
            # 边界触发：Boss 被逼到边界时有更高概率 dash
            if at_boundary and self.dash_cooldown <= 0 and dist < self.dash_dist_threshold:
                # 边界时高概率触发，防止贴墙风筝
                rate = 1.2
                if self.dash_pressure >= self.dash_min_pressure:
                    rate = 2.0  # pressure 足够时提升到 95%
                p_dash = 1.0 - math.exp(-rate * dt)
                if self.rng is not None:
                    r = float(self.rng.random())
                else:
                    r = float(np.random.random())
                
                if r < p_dash:
                    # 触发 dash，方向朝向玩家
                    if dist < 1e-6:
                        self._dash_dir_x, self._dash_dir_y = 1.0, 0.0
                    else:
                        self._dash_dir_x = dxp / dist
                        self._dash_dir_y = dyp / dist
                    
                    self.dash_state = 1
                    self._dash_timer = self.dash_windup_time
                    self.dash_pressure = max(0.0, self.dash_pressure - 0.3)  # 消耗部分 pressure
            
            # 常规触发条件（非边界时）
            elif not at_boundary:
                can_dash = (self.dash_cooldown <= 0 and dist < self.dash_dist_threshold and self.dash_pressure >= self.dash_min_pressure)
                if can_dash:
                    # 将 pressure 映射为触发概率：越被打越容易 dash
                    base = 0.05  # 提升基础概率从 0.02 到 0.05
                    k = 0.40    # 提升系数从 0.35 到 0.40
                    rate = float(np.clip(base + k * self.dash_pressure, 0.0, 1.5))
                    p_dash = 1.0 - math.exp(-rate * dt)

                    if self.rng is not None:
                        r = float(self.rng.random())
                    else:
                        r = float(np.random.random())

                    if r < p_dash:
                        # 进入 WINDUP：锁定方向并清零 pressure
                        if dist < 1e-6:
                            self._dash_dir_x, self._dash_dir_y = 1.0, 0.0
                        else:
                            self._dash_dir_x = dxp / dist
                            self._dash_dir_y = dyp / dist

                        self.dash_state = 1
                        self._dash_timer = self.dash_windup_time
                        self.dash_pressure = 0.0

            # 若没进 dash，再考虑弹幕（互斥）
            if self.dash_state == 0 and self.attack_cooldown <= 0:
                self._shoot_projectiles(player)
                self.attack_cooldown = self.attack_cooldown_time

        # 弹幕总是要更新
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
        # 根据 dash 状态改变颜色
        if self.dash_state == 1:  # WINDUP 前摇
            color = YELLOW  # 黄色警告
        elif self.dash_state == 2:  # DASH 冲刺中
            color = CYAN    # 青色高亮
        elif self.dash_state == 3:  # RECOVER 后摇
            color = PURPLE  # 紫色硬直
        else:
            color = RED     # 普通红色
        
        if self.hit_flash > 0:
            color = (255, 100, 100)
        
        pygame.draw.rect(screen, color, self.get_rect())
        
        # Dash 方向指示器（WINDUP 和 DASH 时显示）
        if self.dash_state in (1, 2):
            # 画一个箭头指示 dash 方向
            arrow_length = 80
            end_x = self.x + self._dash_dir_x * arrow_length
            end_y = self.y + self._dash_dir_y * arrow_length
            pygame.draw.line(screen, WHITE, (int(self.x), int(self.y)), 
                           (int(end_x), int(end_y)), 4)
            # 箭头头部
            pygame.draw.circle(screen, WHITE, (int(end_x), int(end_y)), 8)
        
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
            low=0, high=1, shape=(28,), dtype=np.float32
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

        self.last_collision_damage = 0.0
        self._prev_dash_state = 0
        self._in_dash_window = False
        self._took_dash_hit = False
        self._dash_dodged = False
        self.player = None
        self.boss = None
        self.state = GameState.PLAYING
        self.steps = 0
        self.episode_start_time = 0
        self._phase_2_reward_given = False
    
    def _get_obs(self):
        obs = np.zeros(28, dtype=np.float32)
        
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
        obs[9] = min(len(self.boss.projectiles) / 20.0, 1.0)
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
        
        # Dash 状态 [21-23]
        dash_state_norm, dash_t, dash_dir = self.boss.get_dash_obs()
        obs[21] = dash_state_norm  # 0=MOVE, 0.33=WINDUP, 0.67=DASH, 1.0=RECOVER
        obs[22] = dash_t           # 当前阶段进度 [0,1]
        obs[23] = dash_dir         # 冲刺方向角度 [0,1]
        
        # ===== Dash extra obs [24-27] =====
        dx = self.player.x - self.boss.x
        dy = self.player.y - self.boss.y
        dist = math.sqrt(dx*dx + dy*dy) + 1e-6

        dir_x = self.boss._dash_dir_x
        dir_y = self.boss._dash_dir_y

        # 前向投影（>0 表示在 dash 前方）
        forward = max(0.0, (dx * dir_x + dy * dir_y))
        # 横向距离（离 dash 中轴多远）
        lateral = abs(-dx * dir_y + dy * dir_x)

        obs[24] = np.clip(self.boss.dash_pressure, 0.0, 1.0)
        obs[25] = np.clip(
            self.boss.dash_cooldown / max(1e-6, self.boss.dash_cooldown_time),
            0.0, 1.0
        )
        obs[26] = np.clip(forward / 400.0, 0.0, 1.0)
        obs[27] = np.clip(lateral / 200.0, 0.0, 1.0)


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
            'boss_dash_state': getattr(self.boss, 'dash_state', 0),
            'in_transition': self.state == GameState.PHASE_TRANSITION,
            'steps': self.steps,
            'projectile_count': len(self.boss.projectiles)
        }
    
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        self.player = Player(200, SCREEN_HEIGHT // 2)
        self.boss = Boss(SCREEN_WIDTH - 300, SCREEN_HEIGHT // 2)
        self.boss.set_rng(self.np_random)
        
        self.state = GameState.PLAYING
        self.steps = 0
        self.episode_start_time = 0
        self._phase_2_reward_given = False
        
        observation = self._get_obs()
        info = self._get_info()
        
        return observation, info
    
    def step(self, action):
        dt = 1.0 / FPS
        self.last_collision_damage = 0.0
        self._dash_dodged = False
        # 记录血量变化（连续奖励）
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
        
        # 计算血量变化量
        damage_to_boss = max(0.0, prev_boss_hp - self.boss.hp)
        damage_to_player = max(0.0, prev_player_hp - self.player.hp)
        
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
        
        if truncated and self.state not in (GameState.PLAYER_WIN, GameState.PLAYER_LOSE):
            self.state = GameState.PLAYER_LOSE
            terminated = True
            truncated = False  # 可选：避免既terminated又truncated

        ds = self.boss.dash_state

        # dash windup 开始
        if ds == 1 and self._prev_dash_state == 0:
            self._in_dash_window = True
            self._took_dash_hit = False

        # dash 期间被撞
        if self._in_dash_window and self.last_collision_damage > 0:
            self._took_dash_hit = True

        # dash 结束（进入 MOVE）
        if self._in_dash_window and ds == 0 and self._prev_dash_state in (1, 2, 3):
            self._dash_dodged = (not self._took_dash_hit)
            self._in_dash_window = False

        self._prev_dash_state = ds
        # 连续奖励函数
        reward = self._calculate_reward(damage_to_boss, damage_to_player, terminated)
        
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
                    self.boss.on_hit_by_player()
        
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
            d = self.player.take_damage(self.boss.collision_damage)
            self.last_collision_damage += d
    
    def _calculate_reward(self, damage_to_boss, damage_to_player, terminated):
        """
        连续奖励函数（基于血量变化量）
        
        参数:
            damage_to_boss: 本步对 Boss 造成的伤害量
            damage_to_player: 本步玩家受到的伤害量
            terminated: 是否终局
        
        奖励结构:
            - 每步基础: k_b * (damage_to_boss / 260) - k_p * (damage_to_player / 100) + w_idle
            - Phase 2 奖励: 小额一次性奖励（可选）
            - 胜利奖励: 大额奖励 + 血量/时间bonus
            - 失败惩罚: 基于总剩余血量的连续惩罚
        """
        reward = 0.0
        
        # 1. 每步基础奖励（连续）
        # k_b = 15: 打中一次(20伤害) ≈ +0.69
        # k_p = 12: 吃一发子弹(10伤害) ≈ -1.2
        k_b = 15.0
        k_p = 12.0
        
        reward += k_b * (damage_to_boss / 260.0)
        reward -= k_p * (damage_to_player / 100.0)
        
        # 2. 无交互微小惩罚
        if damage_to_boss == 0 and damage_to_player == 0:
            reward += self.w_idle
        
        # 3. Phase 2 进入奖励（降低到 +1，避免为了奖励硬冲）
        if self.boss.phase == 2 and not self._phase_2_reward_given:
            reward += 1.0
            self._phase_2_reward_given = True
        
        # 4. 胜利奖励
        if self.state == GameState.PLAYER_WIN:
            reward += 50.0
            time_elapsed = self.steps - self.episode_start_time
            time_bonus = self.player.hp / 40.0 + 5.0 / (time_elapsed + 1)
            reward += time_bonus
        
        # 5. 失败惩罚（基于总剩余血量）
        if self.state == GameState.PLAYER_LOSE:
            # 计算 Boss 总剩余血量
            if self.boss.phase == 1:
                # Phase 1 死亡：Boss 还有一整条命 (260) + 当前血量
                remaining_total = self.boss.hp + 260.0
            else:
                # Phase 2 死亡：只剩当前血量
                remaining_total = self.boss.hp
            
            # 失败惩罚: -L_0 - L_1 * (remaining_total / 520)
            L_0 = 8.0  # 基础惩罚
            L_1 = 12.0  # 剩余血量惩罚系数
            reward -= L_0 + L_1 * (remaining_total / 520.0)
        
        # ===== Dash corridor shaping =====
        if self.boss.dash_state in (1, 2):  # WINDUP or DASH
            dx = self.player.x - self.boss.x
            dy = self.player.y - self.boss.y

            fx = self.boss._dash_dir_x
            fy = self.boss._dash_dir_y

            forward = dx * fx + dy * fy
            lateral = abs(-dx * fy + dy * fx)

            corridor = 90.0  # 可调，越大越严格
            if forward > 0 and lateral < corridor:
                # 站在 dash 走廊里
                reward -= 0.15 if self.boss.dash_state == 1 else 0.3
            else:
                # 已经躲到安全区
                reward += 0.01

        if self._dash_dodged:
            reward += 0.5

        if self.boss.dash_state == 2 and self.last_collision_damage > 0:
            reward -= 0.5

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
            font = pygame.font.Font(None, 28)
            
            # Dash 状态文本
            dash_states = {0: "MOVE", 1: "WINDUP!", 2: "DASH!!", 3: "RECOVER"}
            dash_state_text = dash_states.get(self.boss.dash_state, "UNKNOWN")
            
            texts = [
                f"Steps: {self.steps}/{self.max_steps}",
                f"Phase: {self.boss.phase}",
                f"Projectiles: {len(self.boss.projectiles)}",
                f"Dash State: {dash_state_text}",
                f"Dash Pressure: {self.boss.dash_pressure:.2f}",
            ]
            
            if self.state == GameState.PHASE_TRANSITION:
                texts.append(f"TRANSITION: {self.boss.transition_timer:.1f}/{self.boss.transition_duration}")
            
            y = 10
            for text_str in texts:
                # Dash 状态用特殊颜色高亮
                if "WINDUP" in text_str:
                    color = YELLOW
                elif "DASH!!" in text_str:
                    color = CYAN
                elif "RECOVER" in text_str:
                    color = PURPLE
                else:
                    color = WHITE
                    
                text = font.render(text_str, True, color)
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
