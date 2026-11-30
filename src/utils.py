"""
Module for utility functions and configuration file handling.
"""
import random
from pathlib import Path

import torch
import numpy as np
import yaml
import gymnasium as gym
import imageio.v3 as iio

from agent import SAC
from ppo_agent import PPO


def set_seed(seed: int) -> None:
    """Set the random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(filepath: Path) -> dict:
    """Load the YAML configuration file into a standard Python dictionary."""
    with open(filepath, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config


def save_config(config: dict, filepath: Path) -> None:
    """Save a standard Python dictionary into a YAML configuration file."""
    with open(filepath, "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)


def record_movie(env: gym.Env, agent: SAC, filepath: Path, fps: int):
    """Record a movie of the agent interacting with the environment."""
    images = []
    done = False
    state, _ = env.reset()
    img = env.render()
    images.append(img)

    while not done:
        action_tensor = agent.select_action(state, deterministic=True)
        action = action_tensor.cpu().numpy().flatten()

        next_state, _, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        state = next_state

        img = env.render()
        images.append(img)

    iio.imwrite(
        filepath,
        images,
        fps=fps,
        codec="libx264",
        macro_block_size=1,
    )
    print("done")


def build_agent_for_inference(config: dict, state_dim: int, action_dim: int, action_space):
    """Instancia SAC ou PPO conforme `algo` do config da run (ausente -> SAC)."""
    algo = str(config.get("algo", "sac")).lower()
    # Runs anteriores a 2026-07-08 não registram a chave e usavam ReLU.
    activation = config.get("activation", "relu")
    if algo == "ppo":
        return PPO(
            state_dim, action_dim, config["hidden_dim"],
            action_space=action_space, activation=activation,
            init_log_std=config.get("init_log_std", -0.5),
        )
    if algo == "sac":
        return SAC(
            state_dim, action_dim, config["hidden_dim"],
            action_space=action_space, activation=activation,
        )
    raise ValueError(f"Algoritmo desconhecido no config: '{algo}'. Use 'sac' ou 'ppo'.")