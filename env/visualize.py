import argparse
import time
from stable_baselines3 import PPO

from boss_fight_env_dash_fixed_ import BossFightEnv  # 确保导入的是你要录制的 dash 版本

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--deterministic", action="store_true")
    args = ap.parse_args()

    env = BossFightEnv(render_mode="human", max_steps=10800)
    model = PPO.load(args.model, env=env)

    for ep in range(args.episodes):
        obs, info = env.reset()
        ep_r = 0.0
        while True:
            action, _ = model.predict(obs, deterministic=args.deterministic)
            obs, r, terminated, truncated, info = env.step(int(action))
            ep_r += float(r)
            env.render()
            if terminated or truncated:
                print(f"[EP {ep+1}] reward={ep_r:.2f} boss_phase={info['boss_phase']} boss_hp={info['boss_hp']} player_hp={info['player_hp']}")
                break

    env.close()

if __name__ == "__main__":
    main()
