"""
Boss Fight - 完整游戏框架（支持Dash）

包含所有游戏逻辑、动画系统、UI等
支持Boss的Dash冲刺机制和二阶段BGM切换
"""

import pygame
import sys
import math
from pathlib import Path
from enum import Enum
from dataclasses import dataclass
import numpy as np


# ============ 配置 ============

SCREEN_WIDTH = 1280
SCREEN_HEIGHT = 800
FPS = 60

ASSETS_PATH = "assets"

PLAYER_SIZE = (100, 100)
BOSS_SIZE = (150, 150)

# 颜色
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED = (255, 0, 0)
GREEN = (0, 255, 0)
BLUE = (0, 0, 255)
ORANGE = (255, 165, 0)
YELLOW = (255, 255, 0)
CYAN = (0, 255, 255)
PURPLE = (128, 0, 128)
DARK_RED = (139, 0, 0)

# 弹幕图像大小
PROJECTILE_SIZE = 32

# ==================================


class GameState(Enum):
    PLAYING = 1
    PAUSED = 2
    PLAYER_DYING = 3
    BOSS_DYING = 4
    PLAYER_WIN = 5
    PLAYER_LOSE = 6


class BossAnimationType(Enum):
    IDLE = "idle"
    MOVE_PHASE1 = "move_phase1"
    MOVE_PHASE2 = "move_phase2"
    ATTACK_A = "attack_a"
    ATTACK_B = "attack_b"
    ATTACK_C = "attack_c"
    PHASE_TRANS_1 = "phase_trans_1"
    PHASE_TRANS_2 = "phase_trans_2"
    DEFEAT_PHASE2 = "defeat_phase2"
    DASH_A = "dash_a"
    DASH_B = "dash_b"


class PlayerAnimationType(Enum):
    IDLE = "idle"
    MOVE = "move"
    ATTACK = "attack"
    DEFEAT = "defeat"


@dataclass
class Projectile:
    """弹幕"""
    x: float
    y: float
    vx: float
    vy: float
    damage: float
    radius: float = 8
    image: object = None
    
    def update(self, dt):
        self.x += self.vx * dt
        self.y += self.vy * dt
    
    def is_out_of_bounds(self):
        return (self.x < -50 or self.x > SCREEN_WIDTH + 50 or
                self.y < -50 or self.y > SCREEN_HEIGHT + 50)
    
    def collides_with_rect(self, x, y, w, h):
        closest_x = max(x - w//2, min(self.x, x + w//2))
        closest_y = max(y - h//2, min(self.y, y + h//2))
        distance = math.sqrt((self.x - closest_x)**2 + (self.y - closest_y)**2)
        return distance < self.radius
    
    def draw(self, screen):
        if self.image:
            rect = self.image.get_rect(center=(int(self.x), int(self.y)))
            screen.blit(self.image, rect)
        else:
            pygame.draw.circle(screen, ORANGE, (int(self.x), int(self.y)), int(self.radius))


@dataclass
class AttackEffect:
    """攻击特效"""
    x: float
    y: float
    target_x: float
    target_y: float
    lifetime: float = 0.3
    age: float = 0
    image: object = None
    
    def update(self, dt):
        self.age += dt
        return self.age < self.lifetime
    
    def draw(self, screen):
        if self.image:
            progress = min(1.0, self.age / self.lifetime)
            current_x = self.x + (self.target_x - self.x) * progress
            current_y = self.y + (self.target_y - self.y) * progress
            
            angle = math.atan2(self.target_y - self.y, self.target_x - self.x)
            rotated = pygame.transform.rotate(self.image, -math.degrees(angle))
            
            alpha = int(255 * (1 - progress))
            rotated.set_alpha(alpha)
            
            rect = rotated.get_rect(center=(int(current_x), int(current_y)))
            screen.blit(rotated, rect)
        else:
            progress = self.age / self.lifetime
            current_x = self.x + (self.target_x - self.x) * progress
            current_y = self.y + (self.target_y - self.y) * progress
            pygame.draw.line(screen, YELLOW, (int(self.x), int(self.y)), 
                           (int(current_x), int(current_y)), 5)


# ============ 动画系统 ============

class Animation:
    def __init__(self, frames, fps=15, loop=True):
        self.frames = frames
        self.fps = fps
        self.loop = loop
        self.frame_duration = 1.0 / fps
        
        self.current_frame = 0
        self.time_accumulated = 0
        self.finished = False
    
    def update(self, dt):
        if self.finished and not self.loop:
            return
        
        self.time_accumulated += dt
        
        if self.time_accumulated >= self.frame_duration:
            self.time_accumulated -= self.frame_duration
            self.current_frame += 1
            
            if self.current_frame >= len(self.frames):
                if self.loop:
                    self.current_frame = 0
                else:
                    self.current_frame = len(self.frames) - 1
                    self.finished = True
    
    def reset(self):
        self.current_frame = 0
        self.time_accumulated = 0
        self.finished = False
    
    def get_current_frame(self):
        return self.frames[self.current_frame]
    
    def get_frame_number(self):
        return self.current_frame
    
    def is_finished(self):
        return self.finished


class AnimationManager:
    def __init__(self):
        self.animations = {}
        self.current_animation = None
        self.current_type = None
        self.flip_x = False
    
    def add_animation(self, anim_type, animation):
        self.animations[anim_type] = animation
        if self.current_animation is None:
            self.set_animation(anim_type)
    
    def set_animation(self, anim_type, reset=True):
        if anim_type not in self.animations:
            return False
        
        if self.current_type == anim_type and not reset:
            return False
        
        self.current_type = anim_type
        self.current_animation = self.animations[anim_type]
        if reset:
            self.current_animation.reset()
        return True
    
    def update(self, dt):
        if self.current_animation:
            self.current_animation.update(dt)
    
    def get_current_frame(self):
        if self.current_animation:
            frame = self.current_animation.get_current_frame()
            if self.flip_x:
                return pygame.transform.flip(frame, True, False)
            return frame
        return None
    
    def get_frame_number(self):
        if self.current_animation:
            return self.current_animation.get_frame_number()
        return 0
    
    def is_animation_finished(self):
        if self.current_animation:
            return self.current_animation.is_finished()
        return True
    
    def set_flip(self, flip_x):
        self.flip_x = flip_x


class BossAnimationManager(AnimationManager):
    def __init__(self):
        super().__init__()
        self.phase = 1
        self.phase2_transition_state = 0
        self.attack_b_barrage_fired = False
        self.background_switched = False
    
    def start_phase2_transition(self):
        if self.phase2_transition_state == 0:
            self.phase2_transition_state = 1
            self.attack_b_barrage_fired = False
            self.background_switched = False
            self.set_animation(BossAnimationType.PHASE_TRANS_1, reset=True)
            return True
        return False
    
    def update_phase2_transition(self):
        if self.phase2_transition_state != 1:
            return 'not_active'
        
        if self.current_type == BossAnimationType.PHASE_TRANS_1:
            if self.is_animation_finished():
                if BossAnimationType.PHASE_TRANS_2 in self.animations:
                    self.set_animation(BossAnimationType.PHASE_TRANS_2, reset=True)
                    return 'trans1_to_trans2'
                elif BossAnimationType.ATTACK_B in self.animations:
                    self.set_animation(BossAnimationType.ATTACK_B, reset=True)
                    return 'trans1_to_attackb'
                else:
                    self.phase2_transition_state = 2
                    return 'transition_complete'
        
        elif self.current_type == BossAnimationType.PHASE_TRANS_2:
            if self.is_animation_finished():
                if BossAnimationType.ATTACK_B in self.animations:
                    self.set_animation(BossAnimationType.ATTACK_B, reset=True)
                    return 'trans2_to_attackb'
                else:
                    self.phase2_transition_state = 2
                    return 'transition_complete'
        
        elif self.current_type == BossAnimationType.ATTACK_B:
            current_frame = self.get_frame_number()
            
            if current_frame == 137 and not self.attack_b_barrage_fired:
                return 'fire_barrage'
            
            if current_frame == 139 and not self.background_switched:
                return 'switch_background'
            
            if self.is_animation_finished():
                self.phase2_transition_state = 2
                return 'transition_complete'
        
        return 'transitioning'
    
    def set_animation_state(self, state, reset=True):
        if state == 'idle':
            anim_type = BossAnimationType.IDLE
        elif state == 'move':
            anim_type = BossAnimationType.MOVE_PHASE1 if self.phase == 1 else BossAnimationType.MOVE_PHASE2
        elif state == 'attack':
            anim_type = BossAnimationType.ATTACK_A if self.phase == 1 else BossAnimationType.ATTACK_C
        elif state == 'defeat':
            anim_type = BossAnimationType.DEFEAT_PHASE2
        else:
            return False
        
        return self.set_animation(anim_type, reset)


def load_animation_from_folder(folder_path, fps=15, loop=True, scale=None):
    folder = Path(folder_path)
    
    if not folder.exists():
        return None
    
    image_files = sorted(folder.glob("*.png"))
    if not image_files:
        return None
    
    frames = []
    for img_file in image_files:
        try:
            surface = pygame.image.load(str(img_file))
            if scale:
                surface = pygame.transform.scale(surface, scale)
            surface = surface.convert_alpha()
            frames.append(surface)
        except:
            pass
    
    if not frames:
        return None
    
    return Animation(frames, fps, loop)


def create_boss_animation_manager(assets_path, scale):
    base_path = Path(assets_path) / "boss"
    manager = BossAnimationManager()
    
    configs = [
        (BossAnimationType.MOVE_PHASE1, "move/a_processed", 15, True),
        (BossAnimationType.MOVE_PHASE2, "move/b_processed", 15, True),
        (BossAnimationType.ATTACK_A, "attack/a_processed", 20, False),
        (BossAnimationType.ATTACK_B, "attack/b_processed", 20, False),
        (BossAnimationType.ATTACK_C, "attack/c_processed", 20, False),
        (BossAnimationType.PHASE_TRANS_1, "defeat/a_processed", 20, False),
        (BossAnimationType.PHASE_TRANS_2, "defeat/a_2_processed", 20, False),
        (BossAnimationType.DEFEAT_PHASE2, "defeat/b_processed", 15, False),
        (BossAnimationType.DASH_A, "dash/a_processed", 20, False),
        (BossAnimationType.DASH_B, "dash/b_processed", 20, False),
    ]
    
    for anim_type, folder_name, fps, loop in configs:
        anim_path = base_path / folder_name
        animation = load_animation_from_folder(anim_path, fps, loop, scale)
        if animation:
            manager.add_animation(anim_type, animation)
            print(f"  ✓ Loaded Boss animation: {anim_type.value} ({len(animation.frames)} frames)")
        else:
            print(f"  ✗ Failed to load: {anim_type.value} from {folder_name}")
    
    if BossAnimationType.IDLE not in manager.animations:
        if BossAnimationType.MOVE_PHASE1 in manager.animations:
            idle_frame = manager.animations[BossAnimationType.MOVE_PHASE1].frames[0]
            manager.add_animation(BossAnimationType.IDLE, Animation([idle_frame], 1, True))
    
    return manager


def create_player_animation_manager(assets_path, scale):
    base_path = Path(assets_path) / "player"
    manager = AnimationManager()
    
    configs = [
        (PlayerAnimationType.MOVE, "move/a_processed", 15, True),
        (PlayerAnimationType.ATTACK, "attack/a_processed", 20, False),
        (PlayerAnimationType.DEFEAT, "defeat/a_processed", 15, False),
    ]
    
    for anim_type, folder_name, fps, loop in configs:
        anim_path = base_path / folder_name
        animation = load_animation_from_folder(anim_path, fps, loop, scale)
        if animation:
            manager.add_animation(anim_type, animation)
    
    if PlayerAnimationType.IDLE not in manager.animations:
        if PlayerAnimationType.MOVE in manager.animations:
            idle_frame = manager.animations[PlayerAnimationType.MOVE].frames[0]
            manager.add_animation(PlayerAnimationType.IDLE, Animation([idle_frame], 1, True))
    
    return manager


# ============ 游戏实体 ============

class Player:
    def __init__(self, x, y, animation_mgr):
        self.x = x
        self.y = y
        self.width, self.height = PLAYER_SIZE
        self.speed = 300
        self.max_hp = 100
        self.hp = self.max_hp
        self.attack_damage = 30
        self.attack_range = 120
        self.attack_cooldown = 0
        self.attack_cooldown_time = 1.0
        self.invulnerable_time = 0
        self.invulnerable_duration = 0.3
        
        self.animation_mgr = animation_mgr
        self.animation_mgr.set_animation(PlayerAnimationType.IDLE)
        
        self.is_moving = False
        self.is_attacking = False
    
    def move(self, dx, dy, dt):
        length = math.sqrt(dx*dx + dy*dy)
        if length > 0:
            dx /= length
            dy /= length
            self.is_moving = True
        else:
            self.is_moving = False
        
        self.x += dx * self.speed * dt
        self.y += dy * self.speed * dt
        
        self.x = max(self.width//2, min(SCREEN_WIDTH - self.width//2, self.x))
        self.y = max(self.height//2, min(SCREEN_HEIGHT - self.height//2, self.y))
        
        if dx < 0:
            self.animation_mgr.set_flip(True)
        elif dx > 0:
            self.animation_mgr.set_flip(False)
    
    def attack(self, boss):
        if self.attack_cooldown <= 0:
            self.attack_cooldown = self.attack_cooldown_time
            self.is_attacking = True
            self.animation_mgr.set_animation(PlayerAnimationType.ATTACK, reset=True)
            
            dx = boss.x - self.x
            dy = boss.y - self.y
            distance = math.sqrt(dx*dx + dy*dy)
            
            attack_range_total = self.attack_range + max(self.width, self.height)//2 + max(boss.width, boss.height)//2
            
            if distance <= attack_range_total:
                boss.take_damage(self.attack_damage)
                
                angle = math.atan2(dy, dx)
                start_x = self.x + math.cos(angle) * (self.width // 2)
                start_y = self.y + math.sin(angle) * (self.height // 2)
                end_x = start_x + math.cos(angle) * self.attack_range
                end_y = start_y + math.sin(angle) * self.attack_range
                
                return {
                    'start_x': start_x,
                    'start_y': start_y,
                    'end_x': end_x,
                    'end_y': end_y
                }
        return None
    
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
        
        self.animation_mgr.update(dt)
        
        if self.is_attacking:
            if self.animation_mgr.is_animation_finished():
                self.is_attacking = False
                if self.is_moving:
                    self.animation_mgr.set_animation(PlayerAnimationType.MOVE)
                else:
                    self.animation_mgr.set_animation(PlayerAnimationType.IDLE)
        elif not self.is_attacking:
            if self.is_moving:
                self.animation_mgr.set_animation(PlayerAnimationType.MOVE, reset=False)
            else:
                self.animation_mgr.set_animation(PlayerAnimationType.IDLE, reset=False)
    
    def draw(self, screen):
        frame = self.animation_mgr.get_current_frame()
        if frame:
            rect = frame.get_rect(center=(int(self.x), int(self.y)))
            
            if self.invulnerable_time > 0 and int(self.invulnerable_time * 20) % 2 == 0:
                frame = frame.copy()
                frame.set_alpha(128)
            
            screen.blit(frame, rect)
        else:
            color = YELLOW if self.is_attacking else BLUE
            if self.invulnerable_time > 0 and int(self.invulnerable_time * 20) % 2 == 0:
                color = tuple(c // 2 for c in color)
            pygame.draw.rect(screen, color, 
                           (int(self.x - self.width//2), 
                            int(self.y - self.height//2),
                            self.width, self.height))
        
        self.draw_hp_bar(screen)
    
    def draw_hp_bar(self, screen):
        bar_width = 100
        bar_height = 10
        bar_x = self.x - bar_width // 2
        bar_y = self.y - self.height // 2 - 20
        
        pygame.draw.rect(screen, DARK_RED, (bar_x, bar_y, bar_width, bar_height))
        hp_ratio = self.hp / self.max_hp
        pygame.draw.rect(screen, GREEN, (bar_x, bar_y, bar_width * hp_ratio, bar_height))
        pygame.draw.rect(screen, WHITE, (bar_x, bar_y, bar_width, bar_height), 2)


class Boss:
    def __init__(self, x, y, animation_mgr, projectile_image=None):
        self.x = x
        self.y = y
        self.width, self.height = BOSS_SIZE
        self.speed = 100
        self.max_hp = 260
        self.hp = self.max_hp
        self.display_hp = self.max_hp
        self.collision_damage = 15
        self.projectile_speed = 220
        self.projectile_damage = 10
        
        self.projectiles_per_attack = 3
        self.spread_angle = math.pi / 2
        
        self.attack_cooldown = 0
        self.attack_cooldown_time = 2.35
        
        self.phase = 1
        self.phase_2_triggered = False
        self.projectiles = []
        self.projectile_image = projectile_image
        
        self.animation_mgr = animation_mgr
        self.animation_mgr.set_animation_state('move')
        
        self.is_attacking = False
        self.hit_flash = 0
        
        self.preferred_distance = 200
        self.chase_threshold = 300
        
        # Dash机制
        self.dash_state = 0
        self.dash_pressure = 0.0
        self.dash_pressure_decay = 0.25
        self.dash_hit_gain = 0.35
        self.dash_proximity_gain = 0.35
        self.dash_dist_threshold = 280
        self.dash_min_pressure = 0.10
        
        self.dash_windup_time = 1.2
        self.dash_time = 0.25
        self.dash_recover_time = 0.35
        self.dash_distance = 380
        self.dash_speed = self.dash_distance / max(1e-6, self.dash_time)
        self.dash_cooldown_time = 2.0
        self.dash_cooldown = 0.0
        
        self._dash_timer = 0.0
        self._dash_dir_x = 1.0
        self._dash_dir_y = 0.0
    
    def take_damage(self, damage):
        self.hp -= damage
        self.hit_flash = 0.2
        
        # 累积dash压力
        self.dash_pressure = float(min(1.0, self.dash_pressure + self.dash_hit_gain))
        
        if self.phase == 1 and self.hp <= 0 and not self.phase_2_triggered:
            self.hp = 0
            self.enter_phase_2()
        
        if self.phase == 2:
            self.hp = max(0, self.hp)
        
        return damage
    
    def enter_phase_2(self):
        self.phase_2_triggered = True
        self.phase = 2
        self.animation_mgr.phase = 2
        
        self.animation_mgr.start_phase2_transition()
        
        self.speed *= 1.1
        self.attack_cooldown_time *= 1.0
        self.spread_angle = math.pi * 2/3
        self.projectile_speed *= 1.05
        self.projectiles_per_attack = 5
        
        return True  # 通知游戏停止BGM
    
    def get_dash_obs(self):
        """返回dash观测数据（用于AI）"""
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
    
    def update(self, dt, player):
        if self.hit_flash > 0:
            self.hit_flash -= dt
        
        if self.attack_cooldown > 0:
            self.attack_cooldown -= dt
        
        if self.hp <= 0:
            self.display_hp = 0
        elif self.display_hp > self.hp:
            self.display_hp -= dt * 100
            self.display_hp = max(self.hp, self.display_hp)
        
        self.animation_mgr.update(dt)
        
        trans_state = self.animation_mgr.update_phase2_transition()
        
        if trans_state == 'fire_barrage':
            self.shoot_circular_barrage(player)
            self.animation_mgr.attack_b_barrage_fired = True
            return 'fire_barrage'
        
        elif trans_state == 'switch_background':
            self.animation_mgr.background_switched = True
            return 'switch_background'
        
        elif trans_state == 'transition_complete':
            self.animation_mgr.set_animation_state('move')
            self.hp = self.max_hp
            self.display_hp = self.max_hp
            print("Phase 2 start! HP refilled!")
            return 'bgm_switch'
        
        elif trans_state == 'transitioning':
            self.update_projectiles(dt, player)
            return trans_state
        
        # Dash逻辑
        if self.animation_mgr.phase2_transition_state != 1:
            self._update_dash(dt, player)
        
        # 正常攻击和移动（只在非dash状态下执行）
        if self.animation_mgr.phase2_transition_state != 1 and self.dash_state == 0:
            self.ai_move(player, dt)
            
            if self.attack_cooldown <= 0:
                self.shoot_projectiles(player)
                self.attack_cooldown = self.attack_cooldown_time
                self.is_attacking = True
                self.animation_mgr.set_animation_state('attack', reset=True)
        
        # 攻击动画结束检查（只在非dash状态下执行）
        if self.is_attacking:
            if self.animation_mgr.current_type in [BossAnimationType.ATTACK_A, BossAnimationType.ATTACK_C]:
                if self.animation_mgr.is_animation_finished():
                    self.is_attacking = False
                    # 只在非dash状态下才切换到move动画
                    if self.dash_state == 0:
                        self.animation_mgr.set_animation_state('move')
        
        self.update_projectiles(dt, player)
        return None
    
    def _update_dash(self, dt, player):
        """更新Dash逻辑"""
        if self.dash_cooldown > 0:
            self.dash_cooldown -= dt
        
        if self.dash_state == 0 and self.dash_pressure > 0:
            self.dash_pressure = max(0.0, self.dash_pressure - self.dash_pressure_decay * dt)
        
        dx = player.x - self.x
        dy = player.y - self.y
        distance = math.sqrt(dx*dx + dy*dy)
        
        if distance < self.dash_dist_threshold:
            self.dash_pressure = min(1.0, self.dash_pressure + self.dash_proximity_gain * dt)
        
        if self.dash_state == 0:
            if (self.dash_cooldown <= 0 and 
                self.dash_pressure >= self.dash_min_pressure and
                distance < self.dash_dist_threshold):
                
                self.dash_state = 1
                self._dash_timer = 0.0
                
                if distance > 1e-6:
                    self._dash_dir_x = dx / distance
                    self._dash_dir_y = dy / distance
                
                # 停止攻击状态，防止被攻击动画覆盖
                self.is_attacking = False
                
                # 根据phase选择对应的dash动画
                # Phase 1 用 dash_a, Phase 2 用 dash_b
                dash_anim = BossAnimationType.DASH_A if self.phase == 1 else BossAnimationType.DASH_B
                if dash_anim in self.animation_mgr.animations:
                    self.animation_mgr.set_animation(dash_anim, reset=True)
                    print(f"✓ Boss Dash triggered! Phase {self.phase}, Animation: {dash_anim.value}")
                else:
                    print(f"⚠ Dash animation not found: {dash_anim.value}")
        
        elif self.dash_state == 1:
            self._dash_timer += dt
            if self._dash_timer >= self.dash_windup_time:
                self.dash_state = 2
                self._dash_timer = 0.0
                # Windup结束，进入dash执行阶段，继续播放同一个动画
        
        elif self.dash_state == 2:
            self._dash_timer += dt
            
            self.x += self._dash_dir_x * self.dash_speed * dt
            self.y += self._dash_dir_y * self.dash_speed * dt
            
            self.x = max(self.width//2, min(SCREEN_WIDTH - self.width//2, self.x))
            self.y = max(self.height//2, min(SCREEN_HEIGHT - self.height//2, self.y))
            
            if self._dash_timer >= self.dash_time:
                self.dash_state = 3
                self._dash_timer = 0.0
        
        elif self.dash_state == 3:
            self._dash_timer += dt
            if self._dash_timer >= self.dash_recover_time:
                self.dash_state = 0
                self._dash_timer = 0.0
                self.dash_cooldown = self.dash_cooldown_time
                self.dash_pressure = 0.0
                
                self.animation_mgr.set_animation_state('move')
    
    def ai_move(self, player, dt):
        dx = player.x - self.x
        dy = player.y - self.y
        distance = math.sqrt(dx*dx + dy*dy)
        
        if distance < 0.1:
            return
        
        dx /= distance
        dy /= distance
        
        if distance > self.chase_threshold:
            self.x += dx * self.speed * dt
            self.y += dy * self.speed * dt
        elif distance < self.preferred_distance * 0.7:
            self.x -= dx * self.speed * 0.6 * dt
            self.y -= dy * self.speed * 0.6 * dt
        else:
            perp_dx = -dy
            perp_dy = dx
            self.x += perp_dx * self.speed * 0.5 * dt
            self.y += perp_dy * self.speed * 0.5 * dt
        
        self.x = max(self.width//2, min(SCREEN_WIDTH - self.width//2, self.x))
        self.y = max(self.height//2, min(SCREEN_HEIGHT - self.height//2, self.y))
        
        if player.x < self.x:
            self.animation_mgr.set_flip(True)
        else:
            self.animation_mgr.set_flip(False)
    
    def shoot_projectiles(self, player):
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
            
            proj = Projectile(self.x, self.y, vx, vy, self.projectile_damage, 
                            image=self.projectile_image)
            self.projectiles.append(proj)
    
    def shoot_circular_barrage(self, player):
        num_projectiles = 16
        for i in range(num_projectiles):
            angle = (2 * math.pi * i) / num_projectiles
            vx = math.cos(angle) * self.projectile_speed * 0.8
            vy = math.sin(angle) * self.projectile_speed * 0.8
            
            proj = Projectile(self.x, self.y, vx, vy, self.projectile_damage * 0.7,
                            image=self.projectile_image)
            self.projectiles.append(proj)
    
    def update_projectiles(self, dt, player):
        for proj in self.projectiles[:]:
            proj.update(dt)
            if proj.is_out_of_bounds():
                self.projectiles.remove(proj)
    
    def get_rect(self):
        return pygame.Rect(
            self.x - self.width // 2,
            self.y - self.height // 2,
            self.width,
            self.height
        )
    
    def draw(self, screen):
        frame = self.animation_mgr.get_current_frame()
        if frame:
            rect = frame.get_rect(center=(int(self.x), int(self.y)))
            
            if self.hit_flash > 0:
                frame = frame.copy()
                frame.fill((255, 100, 100, 100), special_flags=pygame.BLEND_ADD)
            
            screen.blit(frame, rect)
        else:
            color = RED if self.hit_flash > 0 else PURPLE
            pygame.draw.rect(screen, color,
                           (int(self.x - self.width//2),
                            int(self.y - self.height//2),
                            self.width, self.height))
        
        for proj in self.projectiles:
            proj.draw(screen)
        
        self.draw_hp_bar(screen)
    
    def draw_hp_bar(self, screen):
        bar_width = 200
        bar_height = 20
        bar_x = SCREEN_WIDTH // 2 - bar_width // 2
        bar_y = 30
        
        pygame.draw.rect(screen, DARK_RED, (bar_x, bar_y, bar_width, bar_height))
        hp_ratio = self.display_hp / self.max_hp
        pygame.draw.rect(screen, RED, (bar_x, bar_y, bar_width * hp_ratio, bar_height))
        pygame.draw.rect(screen, WHITE, (bar_x, bar_y, bar_width, bar_height), 3)
        
        font = pygame.font.Font(None, 24)
        phase_text = f"Phase {self.phase}"
        text = font.render(phase_text, True, WHITE)
        text_rect = text.get_rect(center=(SCREEN_WIDTH // 2, bar_y - 15))
        screen.blit(text, text_rect)


# ============ 游戏主类 ============

class BossFightGame:
    def __init__(self):
        pygame.init()
        
        self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
        pygame.display.set_caption("Boss Fight - Demo")
        self.clock = pygame.time.Clock()
        
        # 初始化手柄
        self.joystick = None
        self.init_joystick()
        
        self.font_small = pygame.font.Font(None, 24)
        self.font_medium = pygame.font.Font(None, 36)
        self.font_large = pygame.font.Font(None, 72)
        
        print("Loading animations...")
        player_anim_mgr = create_player_animation_manager(ASSETS_PATH, PLAYER_SIZE)
        boss_anim_mgr = create_boss_animation_manager(ASSETS_PATH, BOSS_SIZE)
        
        self.player = Player(SCREEN_WIDTH // 2, SCREEN_HEIGHT - 150, player_anim_mgr)
        self.boss = Boss(SCREEN_WIDTH // 2, 200, boss_anim_mgr)
        
        self.attack_effects = []
        self.game_state = GameState.PLAYING
        
        self.death_delay = 0
        self.death_delay_time = 2.5
        
        self.backgrounds = [None, None]
        self.current_background = 0
        self.load_backgrounds()
        
        self.load_sounds()
        self.load_projectile_image()
        self.load_attack_effect_image()
        self.play_bgm()
        
        # BGM切换相关
        self.bgm_phase2_switched = False
        self.bgm_delay_timer = 0.0
        self.bgm_delay_duration = 2.0  # 延迟2秒，可以改成1.0
        self.waiting_for_bgm_switch = False
    
    def init_joystick(self):
        """初始化手柄"""
        pygame.joystick.init()
        joystick_count = pygame.joystick.get_count()
        
        if joystick_count > 0:
            self.joystick = pygame.joystick.Joystick(0)
            self.joystick.init()
            print(f"✓ Joystick connected: {self.joystick.get_name()}")
            print(f"  Axes: {self.joystick.get_numaxes()}")
            print(f"  Buttons: {self.joystick.get_numbuttons()}")
            print(f"  Hats: {self.joystick.get_numhats()}")
        else:
            print("⚠ No joystick detected - using keyboard only")
    
    def load_backgrounds(self):
        print("Loading backgrounds...")
        try:
            bg1_path = Path(ASSETS_PATH) / "backgrounds" / "phase1.png"
            if bg1_path.exists():
                bg1 = pygame.image.load(str(bg1_path))
                self.backgrounds[0] = pygame.transform.scale(bg1, (SCREEN_WIDTH, SCREEN_HEIGHT))
                print("  ✓ Phase 1 background loaded")
        except Exception as e:
            print(f"  ✗ Phase 1 background failed: {e}")
        
        try:
            bg2_path = Path(ASSETS_PATH) / "backgrounds" / "phase2.png"
            if bg2_path.exists():
                bg2 = pygame.image.load(str(bg2_path))
                self.backgrounds[1] = pygame.transform.scale(bg2, (SCREEN_WIDTH, SCREEN_HEIGHT))
                print("  ✓ Phase 2 background loaded")
        except Exception as e:
            print(f"  ✗ Phase 2 background failed: {e}")
    
    def load_sounds(self):
        print("Loading audio...")
        
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=512)
                print("  ✓ Mixer initialized")
        except Exception as e:
            print(f"  ✗ Mixer init failed: {e}")
            return
        
        bgm_path = Path(ASSETS_PATH) / "sounds" / "bgm.wav"
        if bgm_path.exists():
            try:
                pygame.mixer.music.load(str(bgm_path))
                print(f"  ✓ BGM loaded: bgm.wav")
            except Exception as e:
                print(f"  ✗ Failed to load bgm.wav: {e}")
        else:
            print("  ⚠ BGM not found: bgm.wav")
    
    def load_projectile_image(self):
        self.projectile_image = None
        try:
            proj_path = Path(ASSETS_PATH) / "effects" / "fireball.png"
            if proj_path.exists():
                img = pygame.image.load(str(proj_path))
                self.projectile_image = pygame.transform.scale(img, (PROJECTILE_SIZE, PROJECTILE_SIZE))
                self.projectile_image = self.projectile_image.convert_alpha()
                self.boss.projectile_image = self.projectile_image
                print("  ✓ Projectile image loaded")
        except Exception as e:
            print(f"  ✗ Projectile image failed: {e}")
    
    def load_attack_effect_image(self):
        self.attack_effect_image = None
        try:
            effect_path = Path(ASSETS_PATH) / "effects" / "slash.png"
            if effect_path.exists():
                img = pygame.image.load(str(effect_path))
                self.attack_effect_image = pygame.transform.scale(img, (100, 50))
                self.attack_effect_image = self.attack_effect_image.convert_alpha()
                print("  ✓ Attack effect loaded")
        except Exception as e:
            print(f"  ✗ Attack effect failed: {e}")
    
    def play_bgm(self):
        try:
            pygame.mixer.music.set_volume(0.3)
            pygame.mixer.music.play(-1)
        except:
            pass
    
    def switch_to_phase2_bgm(self):
        """切换到二阶段BGM"""
        try:
            bgm2_path = Path(ASSETS_PATH) / "sounds" / "bgm2.wav"
            if bgm2_path.exists():
                pygame.mixer.music.load(str(bgm2_path))
                pygame.mixer.music.set_volume(0.3)
                pygame.mixer.music.play(-1)
                print("✓ Switched to Phase 2 BGM: bgm2.wav")
            else:
                print("⚠ Phase 2 BGM not found: bgm2.wav")
        except Exception as e:
            print(f"✗ Failed to switch Phase 2 BGM: {e}")
    
    def handle_input(self, dt):
        """处理输入 - 支持键盘和手柄"""
        dx = 0
        dy = 0
        press_attack = False
        press_pause = False
        press_restart = False
        press_quit = False
        
        # 键盘输入
        keys = pygame.key.get_pressed()
        if keys[pygame.K_w]: dy -= 1
        if keys[pygame.K_s]: dy += 1
        if keys[pygame.K_a]: dx -= 1
        if keys[pygame.K_d]: dx += 1
        if keys[pygame.K_j]: press_attack = True
        if keys[pygame.K_p] or keys[pygame.K_ESCAPE]: press_pause = True
        if keys[pygame.K_r]: press_restart = True
        
        # Xbox手柄输入
        if self.joystick:
            # 左摇杆控制移动（死区阈值0.2）
            DEADZONE = 0.2
            axis_x = self.joystick.get_axis(0)  # 左摇杆X轴
            axis_y = self.joystick.get_axis(1)  # 左摇杆Y轴
            
            if abs(axis_x) > DEADZONE:
                dx += axis_x
            if abs(axis_y) > DEADZONE:
                dy += axis_y
            
            # 十字键控制移动（备选）
            if self.joystick.get_numhats() > 0:
                hat = self.joystick.get_hat(0)
                dx += hat[0]
                dy -= hat[1]
            
            # Xbox按钮映射
            if self.joystick.get_numbuttons() >= 10:
                # A键(按钮0) - 攻击
                if self.joystick.get_button(0):
                    press_attack = True
                
                # Start键(按钮7) - 暂停
                if self.joystick.get_button(7):
                    press_pause = True
                
                # Back键(按钮6) - 重开
                if self.joystick.get_button(6):
                    press_restart = True
                
                # B键(按钮1) - 退出（在游戏结束画面）
                if self.joystick.get_button(1):
                    press_quit = True
            
            # RT扳机也可以攻击（轴5，值>0.5）
            if self.joystick.get_numaxes() >= 6:
                if self.joystick.get_axis(5) > 0.5:
                    press_attack = True
        
        # 处理暂停
        if press_pause:
            if self.game_state == GameState.PLAYING:
                self.game_state = GameState.PAUSED
                print("Game Paused")
                return
            elif self.game_state == GameState.PAUSED:
                self.game_state = GameState.PLAYING
                print("Game Resumed")
                return
        
        # 处理重开
        if press_restart:
            print("Restarting game...")
            self.__init__()
            return
        
        # 处理退出（只在游戏结束画面）
        if press_quit and self.game_state in [GameState.PLAYER_WIN, GameState.PLAYER_LOSE]:
            import sys
            pygame.quit()
            sys.exit()
        
        # 暂停时不处理移动和攻击
        if self.game_state == GameState.PAUSED:
            return
        
        # 应用移动
        self.player.move(dx, dy, dt)
        
        # 应用攻击
        if press_attack:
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
    
    def update(self, dt):
        # 暂停时不更新游戏
        if self.game_state == GameState.PAUSED:
            return
        
        if self.game_state == GameState.PLAYER_DYING or self.game_state == GameState.BOSS_DYING:
            self.death_delay += dt
            
            if self.game_state == GameState.PLAYER_DYING:
                self.player.animation_mgr.update(dt)
            else:
                self.boss.animation_mgr.update(dt)
                self.boss.update_projectiles(dt, self.player)
            
            if self.death_delay >= self.death_delay_time:
                if self.game_state == GameState.PLAYER_DYING:
                    self.game_state = GameState.PLAYER_LOSE
                else:
                    self.game_state = GameState.PLAYER_WIN
            return
        
        if self.game_state == GameState.PLAYER_WIN or self.game_state == GameState.PLAYER_LOSE:
            return
        
        self.player.update(dt)
        event = self.boss.update(dt, self.player)
        
        if event == 'switch_background':
            self.current_background = 1
            print("Background switched to Phase 2!")
        
        # 检查Boss是否进入Phase 2（一阶段死亡）
        if self.boss.phase_2_triggered and not self.bgm_phase2_switched and not self.waiting_for_bgm_switch:
            # 立即停止BGM
            try:
                pygame.mixer.music.stop()
                print("✓ BGM stopped - Boss entering Phase 2")
            except:
                pass
            self.waiting_for_bgm_switch = True
            self.bgm_delay_timer = 0.0
        
        # 延迟计时
        if self.waiting_for_bgm_switch:
            self.bgm_delay_timer += dt
        
        # 检查BGM切换（转场完成后的延迟切换）
        if event == 'bgm_switch' and self.waiting_for_bgm_switch:
            # 转场完成，但继续等待延迟
            pass
        
        # 延迟时间到，播放Phase 2 BGM
        if self.waiting_for_bgm_switch and self.bgm_delay_timer >= self.bgm_delay_duration:
            self.switch_to_phase2_bgm()
            self.bgm_phase2_switched = True
            self.waiting_for_bgm_switch = False
        
        for effect in self.attack_effects[:]:
            if not effect.update(dt):
                self.attack_effects.remove(effect)
        
        # 碰撞检测
        player_rect = pygame.Rect(
            self.player.x - self.player.width // 2,
            self.player.y - self.player.height // 2,
            self.player.width,
            self.player.height
        )
        
        for proj in self.boss.projectiles[:]:
            if proj.collides_with_rect(self.player.x, self.player.y, 
                                       self.player.width, self.player.height):
                self.player.take_damage(proj.damage)
                self.boss.projectiles.remove(proj)
        
        boss_rect = self.boss.get_rect()
        if player_rect.colliderect(boss_rect):
            self.player.take_damage(self.boss.collision_damage)
        
        if self.player.hp <= 0 and self.game_state == GameState.PLAYING:
            self.game_state = GameState.PLAYER_DYING
            self.death_delay = 0
            self.player.animation_mgr.set_animation(PlayerAnimationType.DEFEAT, reset=True)
            print("Player defeated! Playing death animation...")
        
        elif (self.boss.hp <= 0 and 
              self.boss.phase == 2 and 
              self.boss.animation_mgr.phase2_transition_state == 2 and
              self.game_state == GameState.PLAYING):
            self.game_state = GameState.BOSS_DYING
            self.death_delay = 0
            self.boss.animation_mgr.set_animation_state('defeat', reset=True)
            print("Boss defeated! Playing death animation...")
    
    def draw(self):
        if self.backgrounds[self.current_background]:
            self.screen.blit(self.backgrounds[self.current_background], (0, 0))
        else:
            self.screen.fill((20, 20, 40))
        
        for effect in self.attack_effects:
            effect.draw(self.screen)
        
        self.player.draw(self.screen)
        self.boss.draw(self.screen)
        
        self.draw_ui()
        
        if self.game_state == GameState.PAUSED:
            self.draw_pause_screen()
        elif self.game_state == GameState.PLAYER_WIN or self.game_state == GameState.PLAYER_LOSE:
            self.draw_game_over()
        
        pygame.display.flip()
    
    def draw_ui(self):
        hints = []
        
        # 如果有手柄连接，显示手柄名称和手柄控制
        if self.joystick:
            hints.extend([
                f"🎮 {self.joystick.get_name()}",
                "Left Stick / D-Pad - Move",
                "A / RT - Attack",
                "Start - Pause",
                "Back - Restart",
                ""
            ])
        else:
            hints.extend([
                "WASD - Move",
                "J - Attack",
                "P/ESC - Pause",
                "R - Restart",
                ""
            ])
        
        hints.extend([
            f"Phase 1: 3 bullets, 90° spread",
            f"Phase 2: 5 bullets, 120° spread",
            f"Transition: 16 bullets, 360°"
        ])
        
        y = 10
        for hint in hints:
            text = self.font_small.render(hint, True, WHITE)
            self.screen.blit(text, (10, y))
            y += 25
        
        # Dash状态显示
        dash_states = {0: "MOVE", 1: "WINDUP!", 2: "DASH!!", 3: "RECOVER"}
        dash_state_text = dash_states.get(self.boss.dash_state, "UNKNOWN")
        
        dash_color = WHITE
        if self.boss.dash_state == 1:
            dash_color = YELLOW
        elif self.boss.dash_state == 2:
            dash_color = CYAN
        elif self.boss.dash_state == 3:
            dash_color = PURPLE
        
        dash_text = f"Boss Dash: {dash_state_text} | Pressure: {self.boss.dash_pressure:.2f}"
        text = self.font_small.render(dash_text, True, dash_color)
        self.screen.blit(text, (SCREEN_WIDTH - 450, SCREEN_HEIGHT - 30))
    
    def draw_pause_screen(self):
        """绘制暂停画面"""
        overlay = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 150))
        self.screen.blit(overlay, (0, 0))
        
        pause_text = self.font_large.render("PAUSED", True, YELLOW)
        pause_rect = pause_text.get_rect(center=(SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 - 50))
        self.screen.blit(pause_text, pause_rect)
        
        if self.joystick:
            hint = self.font_medium.render("Start - Resume | Back - Restart | B - Quit", True, WHITE)
        else:
            hint = self.font_medium.render("P/ESC - Resume | R - Restart | ESC - Quit", True, WHITE)
        hint_rect = hint.get_rect(center=(SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 + 50))
        self.screen.blit(hint, hint_rect)
    
    def draw_game_over(self):
        overlay = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 180))
        self.screen.blit(overlay, (0, 0))
        
        if self.game_state == GameState.PLAYER_WIN:
            text = self.font_large.render("VICTORY!", True, YELLOW)
        else:
            text = self.font_large.render("DEFEATED", True, RED)
        
        text_rect = text.get_rect(center=(SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 - 50))
        self.screen.blit(text, text_rect)
        
        if self.joystick:
            hint = self.font_medium.render("Back - Restart | B - Quit", True, WHITE)
        else:
            hint = self.font_medium.render("R - Restart | ESC - Quit", True, WHITE)
        hint_rect = hint.get_rect(center=(SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 + 50))
        self.screen.blit(hint, hint_rect)
    
    def run(self):
        running = True
        while running:
            dt = self.clock.tick(FPS) / 1000.0
            
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_r:
                        self.__init__()
            
            self.handle_input(dt)
            self.update(dt)
            self.draw()
        
        pygame.quit()


if __name__ == "__main__":
    game = BossFightGame()
    game.run()
