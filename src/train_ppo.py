"""
Training script for PPO agent in MuJoCo Humanoid environment.

Gera a mesma estrutura de saída do train.py (SAC):
runs/ppo_<env>_<data>/{config.yaml, training_history.csv, final_model.pt,
checkpoint.pt, obs_stats.npz}
"""
from pathlib import Path
from datetime import datetime

import numpy as np
import torch

from ppo_agent import PPO, ObsNormalizer
from environment import make_ppo_vec_env
from utils import set_seed, load_config, save_config


def train(config_filename: Path = Path("config_ppo.yaml"), device_id: str = "cpu"):
    """Train the PPO agent in the MuJoCo Humanoid environment."""
    config = load_config(config_filename)
    config["algo"] = "ppo"
    config.setdefault("activation", "tanh")
    config.setdefault("normalize_obs", True)
    device = torch.device(device_id)

    set_seed(config["seed"])

    run_name = "ppo_" + config["env_name"] + "_" + datetime.now().strftime("%Y-%m-%d_%Hh%Mm%Ss")
    run_dir = Path(config["log_dir"]) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    save_config(config.copy(), run_dir / "config.yaml")

    history_file = run_dir / "training_history.csv"
    with open(history_file, "w", encoding="utf-8") as f:
        f.write("Step,Reward\n")

    num_envs = config["num_envs"]
    rollout_steps = config["rollout_steps"]
    batch_size = num_envs * rollout_steps
    num_updates = config["total_steps"] // batch_size
    if num_updates * batch_size != config["total_steps"]:
        print(
            f"Aviso: total_steps não é múltiplo de num_envs*rollout_steps ({batch_size}); "
            f"serão executados {num_updates * batch_size} passos."
        )

    envs, state_dim, action_dim = make_ppo_vec_env(config["env_name"], num_envs)
    print(f"| State space: {state_dim}, Action space: {action_dim}")

    agent = PPO(
        state_dim=state_dim,
        action_dim=action_dim,
        hidden_dim=config["hidden_dim"],
        action_space=envs.single_action_space,
        lr=config["lr"],
        gamma=config["gamma"],
        gae_lambda=config["gae_lambda"],
        eps_clip=config["eps_clip"],
        dual_clip=config.get("dual_clip"),
        value_clip=config.get("value_clip", False),
        advantage_normalization=config.get("advantage_normalization", True),
        recompute_advantage=config.get("recompute_advantage", False),
        vf_coef=config["vf_coef"],
        ent_coef=config["ent_coef"],
        max_grad_norm=config.get("max_grad_norm"),
        return_scaling=config.get("return_scaling", True),
        init_log_std=config.get("init_log_std", -0.5),
        device=device,
        activation=config["activation"],
    )

    normalizer = ObsNormalizer(state_dim) if config["normalize_obs"] else None
    norm = (lambda x, update=True: normalizer(x, update)) if normalizer else (
        lambda x, update=True: x.astype(np.float32)
    )

    print(f"Total timesteps: {num_updates * batch_size} ({num_updates} atualizações)")

    obs, _ = envs.reset(seed=config["seed"])
    obs = norm(obs)
    episode_reward = np.zeros(num_envs)
    global_step = 0
    recent_rewards: list[float] = []

    for update in range(1, num_updates + 1):
        if config.get("lr_decay", True):
            agent.set_lr(config["lr"] * (1.0 - (update - 1) / num_updates))

        T, N = rollout_steps, num_envs
        buf = {
            "obs": np.zeros((T, N, state_dim), np.float32),
            "next_obs": np.zeros((T, N, state_dim), np.float32),
            "actions": np.zeros((T, N, action_dim), np.float32),
            "logp_old": np.zeros((T, N), np.float32),
            "rewards": np.zeros((T, N), np.float32),
            "terminated": np.zeros((T, N), np.float32),
            "truncated": np.zeros((T, N), np.float32),
        }

        for t in range(T):
            u, logp, env_action = agent.act(obs)
            new_obs_raw, reward, terminated, truncated, info = envs.step(env_action)
            global_step += N
            episode_reward += reward

            new_obs = norm(new_obs_raw)
            next_obs = new_obs.copy()  # transição real: para envs finalizados, usa final_obs

            done = np.logical_or(terminated, truncated)
            if done.any():
                final_obs, final_mask = info["final_obs"], info["_final_obs"]
                for i in np.where(done)[0]:
                    if final_mask[i]:
                        next_obs[i] = norm(np.asarray(final_obs[i])[None], update=False)[0]
                    print(f"Step: {global_step}, Reward: {episode_reward[i]:.2f}")
                    recent_rewards.append(float(episode_reward[i]))
                    with open(history_file, "a", encoding="utf-8") as f:
                        f.write(f"{global_step},{episode_reward[i]:.2f}\n")
                    episode_reward[i] = 0.0

            buf["obs"][t], buf["next_obs"][t] = obs, next_obs
            buf["actions"][t], buf["logp_old"][t] = u, logp
            buf["rewards"][t] = reward
            buf["terminated"][t], buf["truncated"][t] = terminated, truncated
            obs = new_obs

        stats = agent.update(buf, config["update_epochs"], config["minibatch_size"])
        mean_ep = np.mean(recent_rewards[-20:]) if recent_rewards else float("nan")
        print(
            f"[Update {update}/{num_updates}] step={global_step} ep_rew(20)={mean_ep:.2f} "
            f"loss={stats['loss']:.3f} vf={stats['vf_loss']:.3f} ent={stats['ent']:.2f} "
            f"kl={stats['kl']:.4f} clipfrac={stats['clipfrac']:.3f}"
        )

    agent.save_model(run_dir / "final_model.pt")          # só o ator (inferência)
    agent.save_checkpoint(run_dir / "checkpoint.pt")      # estado completo
    if normalizer is not None:
        normalizer.save(run_dir / "obs_stats.npz")

    envs.close()


if __name__ == "__main__":
    train()