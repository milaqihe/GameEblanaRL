# Eblana RL Boss Fight

A custom game environment for experimenting with reinforcement learning in a boss-fight scenario.

This project is mainly a **personal checkpoint** combining:
- Custom 2D game environment (pygame)
- Reinforcement Learning (PPO via stable-baselines3)
- Behavior learning for skill avoidance (dash) and attack timing

---

## Project Structure

```python
Eblana/
│  requirements.txt        # Python dependencies
│  README.md               # Project description
│
├─env/                     # RL environments & training scripts
│  │  boss_fight_env_matched.py        # Environment without dash
│  │  boss_fight_env_dash.py           # Environment with dash
│  │  boss_fight_env_dash_fixed_.py    # Dash env (reward shaping experiments)
│  │
│  │  train_env_matched.py             # Training script (no dash)
│  │  train_env_dash.py                # Training script (with dash)
│  │  train_ver4.py                    # Experimental training version
│  │
│  │  visualize.py                     # Environment visualization
│  │  visualize_env_dash.py
│
├─demo/                    # Playable demos (human & AI)
│  │  demo_ai.py                       # AI demo (main entry)
│  │  demo_ai_no_dash.py               # AI demo (no dash)
│  │  boss_fight_no_dash.py
│  │  boss_fight_with_dash.py
│  │
│  └─assets/               # Game assets (sprites / audio)
│      ├─backgrounds/
│      ├─boss/
│      ├─player/
│      ├─effects/
│      └─sounds/
│
├─models/                  # Trained RL models
│  ├─env_matched/
│  │      best_model.zip
│  │      ppo_final.zip
│  │
│  └─env_dash/
│         best_model.zip
│         ppo_final.zip

```

---

## Environments

- **No-dash environment**  
  Baseline environment without boss dash behavior

- **Dash environment**  
  Boss has a high-risk dash skill requiring anticipation and avoidance

---

 ## Dependencies

```bash
pip install -r requirements.txt
```

---

## Training

```bash
# version without dash
python env/train_env_matched.py
# version with dash
python env/train_env_dash.py
```

## Assets Setup

Before running the demo, unzip the assets package:

```bash
cd demo
unzip assets.zip
```

This will create the `assets/` directory required for rendering and audio.

## How to Run Demo

```bash
# Human-controlled demo (keyboard & shoubin)
python demo/demo_ai_no_dash.py
python demo/demo_aii.py

# AI-controlled demo
python demo/demo_ai_no_dash.py --model models/env_matched/best_model.zip
python demo/demo_aii.py --model models/dash/best_model.zip
```

## Notes

## Notes

Visual and audio assets (characters, animations, and music) are sourced from **Arknights** public game resources (wiki and in-game materials).

They are used **strictly for non-commercial, educational, and personal learning purposes**.

All rights remain with the original creators.

This repository is not intended as a fully polished framework, but as an experimental and learning-oriented project.