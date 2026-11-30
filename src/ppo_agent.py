"""
Proximal Policy Optimization (PPO) agent implementation.

Port em PyTorch puro da classe PPO do Tianshou (PPO -> A2C -> ActorCriticOnPolicyAlgorithm),
sem dependência do Tianshou. Mantém a mesma lógica:
  * GAE com bootstrap em truncamentos;
  * clipping da razão de probabilidades (eps_clip) e dual clip opcional;
  * value clip opcional;
  * normalização de vantagem por minibatch;
  * return scaling (divisão pelo desvio padrão corrente dos retornos);
  * perda total = clip_loss + vf_coef * vf_loss - ent_coef * entropia.

A interface de inferência (select_action / save_model / load_model) segue a do SAC
do projeto, de modo que enjoy.py, compare.py e record_movie funcionem sem mudanças.
"""
from pathlib import Path

import numpy as np
import torch
from torch import nn, optim
from torch.distributions.normal import Normal
from gymnasium.spaces import Space

LOG_STD_MIN = -20
LOG_STD_MAX = 2


# --------------------------------------------------------------------------- #
# Estatísticas correntes / normalização de observações
# --------------------------------------------------------------------------- #
class RunningMeanStd:
    """Média e variância correntes (algoritmo de Welford em lote)."""

    def __init__(self, shape: tuple = (), epsilon: float = 1e-4):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = float(epsilon)

    def update(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float64).reshape(-1, *self.mean.shape)
        batch_mean, batch_var, batch_count = x.mean(axis=0), x.var(axis=0), x.shape[0]

        delta = batch_mean - self.mean
        total = self.count + batch_count
        new_mean = self.mean + delta * batch_count / total
        m2 = (
            self.var * self.count
            + batch_var * batch_count
            + np.square(delta) * self.count * batch_count / total
        )
        self.mean, self.var, self.count = new_mean, m2 / total, total


class ObsNormalizer:
    """Normaliza observações de ambientes vetorizados.

    Salva as estatísticas no mesmo formato de `environment.save_obs_stats`
    (mean, var, count), então o `enjoy.py`/`compare.py` as carregam via
    `NormalizeObservation` de ambiente único sem alterações.
    """

    def __init__(self, obs_dim: int, epsilon: float = 1e-8):
        self.rms = RunningMeanStd(shape=(obs_dim,))
        self.epsilon = epsilon

    def __call__(self, obs: np.ndarray, update: bool = True) -> np.ndarray:
        if update:
            self.rms.update(obs)
        return ((obs - self.rms.mean) / np.sqrt(self.rms.var + self.epsilon)).astype(np.float32)

    def save(self, filepath: Path) -> None:
        np.savez(filepath, mean=self.rms.mean, var=self.rms.var, count=self.rms.count)


# --------------------------------------------------------------------------- #
# Redes
# --------------------------------------------------------------------------- #
def _activation(name: str):
    name = name.lower()
    if name not in ("tanh", "relu"):
        raise ValueError(f"Ativação inválida: '{name}'. Use 'tanh' ou 'relu'.")
    return nn.Tanh if name == "tanh" else nn.ReLU


def _init(layer: nn.Linear, gain: float) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer


def _mlp(in_dim: int, hidden_dim: int, act_fn) -> nn.Sequential:
    """Mesma profundidade do corpo das redes do SAC (3 camadas ocultas)."""
    gain = float(np.sqrt(2.0))
    return nn.Sequential(
        _init(nn.Linear(in_dim, hidden_dim), gain), act_fn(),
        _init(nn.Linear(hidden_dim, hidden_dim), gain), act_fn(),
        _init(nn.Linear(hidden_dim, hidden_dim), gain), act_fn(),
    )


class PPOActor(nn.Module):
    """Política gaussiana (desvio padrão independente do estado).

    A gaussiana atua no espaço normalizado [-1, 1]; a ação enviada ao ambiente é
    clip(u, -1, 1) * action_scale + action_bias. Assim a escala inicial da
    exploração é adequada mesmo para o Humanoid (ações em [-0.4, 0.4]).
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dim: int,
        action_scale: torch.Tensor,
        action_bias: torch.Tensor,
        activation: str = "tanh",
        init_log_std: float = -0.5,
    ):
        super().__init__()
        self.body = _mlp(state_dim, hidden_dim, _activation(activation))
        self.mean_head = _init(nn.Linear(hidden_dim, action_dim), 0.01)
        self.log_std = nn.Parameter(torch.full((action_dim,), float(init_log_std)))
        self.register_buffer("action_scale", action_scale)
        self.register_buffer("action_bias", action_bias)

    def dist(self, state: torch.Tensor) -> Normal:
        mean = self.mean_head(self.body(state))
        std = self.log_std.clamp(LOG_STD_MIN, LOG_STD_MAX).exp().expand_as(mean)
        return Normal(mean, std)

    def to_env_action(self, u: torch.Tensor) -> torch.Tensor:
        return torch.clamp(u, -1.0, 1.0) * self.action_scale + self.action_bias


class PPOCritic(nn.Module):
    """Crítico de estado V(s)."""

    def __init__(self, state_dim: int, hidden_dim: int, activation: str = "tanh"):
        super().__init__()
        self.body = _mlp(state_dim, hidden_dim, _activation(activation))
        self.head = _init(nn.Linear(hidden_dim, 1), 1.0)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(state)).squeeze(-1)


# --------------------------------------------------------------------------- #
# Agente
# --------------------------------------------------------------------------- #
class PPO:
    """Proximal Policy Optimization (arXiv:1707.06347)."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dim: int,
        action_space: Space | None = None,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        eps_clip: float = 0.2,
        dual_clip: float | None = None,
        value_clip: bool = False,
        advantage_normalization: bool = True,
        recompute_advantage: bool = False,
        vf_coef: float = 0.5,
        ent_coef: float = 0.0,
        max_grad_norm: float | None = 0.5,
        return_scaling: bool = True,
        max_batchsize: int = 4096,
        init_log_std: float = -0.5,
        device: torch.device = torch.device("cpu"),
        activation: str = "tanh",
    ):
        assert dual_clip is None or dual_clip > 1.0, (
            f"Dual-clip PPO parameter should greater than 1.0 but got {dual_clip}"
        )
        assert 0.0 <= gae_lambda <= 1.0, f"GAE lambda should be in [0, 1] but got: {gae_lambda}"

        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.eps_clip = eps_clip
        self.dual_clip = dual_clip
        self.value_clip = value_clip
        self.advantage_normalization = advantage_normalization
        self.recompute_adv = recompute_advantage
        self.vf_coef = vf_coef
        self.ent_coef = ent_coef
        self.max_grad_norm = max_grad_norm
        self.return_scaling = return_scaling
        self.max_batchsize = max_batchsize
        self.lr = lr
        self.device = device
        self.activation = activation.lower()
        self._eps = 1e-8
        self.ret_rms = RunningMeanStd()

        if action_space is None:
            action_scale = torch.ones(action_dim, device=device)
            action_bias = torch.zeros(action_dim, device=device)
        else:
            action_scale = torch.tensor(
                (action_space.high - action_space.low) / 2.0, dtype=torch.float32, device=device
            )
            action_bias = torch.tensor(
                (action_space.high + action_space.low) / 2.0, dtype=torch.float32, device=device
            )

        self.actor = PPOActor(
            state_dim, action_dim, hidden_dim, action_scale, action_bias,
            activation=self.activation, init_log_std=init_log_std,
        ).to(device)
        self.critic = PPOCritic(state_dim, hidden_dim, activation=self.activation).to(device)

        self._params = list(self.actor.parameters()) + list(self.critic.parameters())
        self.optim = optim.Adam(self._params, lr=lr, eps=1e-5)

    # ------------------------------------------------------------------ #
    # Interação com o ambiente
    # ------------------------------------------------------------------ #
    def select_action(self, state: np.ndarray, deterministic: bool = False) -> torch.Tensor:
        """Mesma assinatura do SAC: devolve tensor (1, action_dim) na escala do ambiente."""
        tensor_state = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            dist = self.actor.dist(tensor_state)
            u = dist.mean if deterministic else dist.sample()
            return self.actor.to_env_action(u)

    @torch.no_grad()
    def act(self, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Amostra ações para um lote de observações (N, state_dim).

        Retorna (u, log_prob, ação_do_ambiente). `u` é a amostra gaussiana crua,
        que deve ser guardada no rollout (a razão da PPO é calculada sobre `u`).
        """
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        dist = self.actor.dist(obs_t)
        u = dist.sample()
        logp = dist.log_prob(u).sum(-1)
        env_action = self.actor.to_env_action(u)
        return u.cpu().numpy(), logp.cpu().numpy(), env_action.cpu().numpy()

    def set_lr(self, lr: float) -> None:
        self.lr = lr
        for group in self.optim.param_groups:
            group["lr"] = lr

    # ------------------------------------------------------------------ #
    # Retornos e vantagens (GAE)
    # ------------------------------------------------------------------ #
    def _values(self, obs: torch.Tensor) -> torch.Tensor:
        chunks = []
        with torch.no_grad():
            for i in range(0, len(obs), self.max_batchsize):
                chunks.append(self.critic(obs[i:i + self.max_batchsize]))
        return torch.cat(chunks, dim=0)

    def _returns_and_advantages(self, ro: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Calcula (returns, advantages, v_s_antigo) em tensores achatados (T*N,)."""
        T, N = ro["rewards"].shape
        v_s = self._values(ro["obs"])                     # valor antigo (escala do crítico)
        v_next = self._values(ro["next_obs"])
        v_s_np = v_s.cpu().numpy().reshape(T, N)
        v_next_np = v_next.cpu().numpy().reshape(T, N)

        scale = np.sqrt(self.ret_rms.var + self._eps) if self.return_scaling else 1.0
        v_s_u, v_next_u = v_s_np * scale, v_next_np * scale   # desnormaliza

        rewards, terminated, truncated = ro["rewards"], ro["terminated"], ro["truncated"]
        adv = np.zeros((T, N), dtype=np.float64)
        last = np.zeros(N, dtype=np.float64)
        for t in reversed(range(T)):
            # Bootstrap em truncamentos (V(s') da obs real); corta só em terminação.
            delta = rewards[t] + self.gamma * v_next_u[t] * (1.0 - terminated[t]) - v_s_u[t]
            # A cauda do GAE é interrompida em qualquer fim de episódio.
            done = np.logical_or(terminated[t], truncated[t]).astype(np.float64)
            last = delta + self.gamma * self.gae_lambda * (1.0 - done) * last
            adv[t] = last

        unnormalized_returns = adv + v_s_u
        if self.return_scaling:
            returns = unnormalized_returns / scale
            self.ret_rms.update(unnormalized_returns)
        else:
            returns = unnormalized_returns

        to_t = lambda x: torch.as_tensor(x.reshape(-1), dtype=torch.float32, device=self.device)
        return to_t(returns), to_t(adv), v_s

    # ------------------------------------------------------------------ #
    # Atualização
    # ------------------------------------------------------------------ #
    @staticmethod
    def _split(n: int, batch_size: int, device) -> list[torch.Tensor]:
        """Índices embaralhados em minibatches; o último, se menor, é fundido ao anterior."""
        perm = torch.randperm(n, device=device)
        chunks = list(torch.split(perm, batch_size))
        if len(chunks) > 1 and len(chunks[-1]) < batch_size:
            chunks[-2] = torch.cat([chunks[-2], chunks[-1]])
            chunks.pop()
        return chunks

    def update(self, rollout: dict, epochs: int, minibatch_size: int) -> dict:
        """Atualiza a política com um rollout.

        `rollout` contém arrays numpy com forma (T, N, ...):
        obs, actions (amostra crua u), logp_old, rewards, terminated, truncated, next_obs.
        """
        T, N = rollout["rewards"].shape
        dev = self.device
        flat = lambda x: torch.as_tensor(
            x.reshape(T * N, *x.shape[2:]), dtype=torch.float32, device=dev
        )
        ro = {
            "obs": flat(rollout["obs"]),
            "next_obs": flat(rollout["next_obs"]),
            "rewards": rollout["rewards"].astype(np.float64),
            "terminated": rollout["terminated"].astype(np.float64),
            "truncated": rollout["truncated"].astype(np.float64),
        }
        act = flat(rollout["actions"])
        logp_old = flat(rollout["logp_old"])
        returns, adv_all, v_old = self._returns_and_advantages(ro)

        stats = {"loss": [], "actor_loss": [], "vf_loss": [], "ent": [], "kl": [], "clipfrac": []}

        for epoch in range(epochs):
            if self.recompute_adv and epoch > 0:
                returns, adv_all, v_old = self._returns_and_advantages(ro)

            for idx in self._split(T * N, minibatch_size, dev):
                obs_b, act_b = ro["obs"][idx], act[idx]
                dist = self.actor.dist(obs_b)

                # ---- ator ----
                adv = adv_all[idx]
                if self.advantage_normalization:
                    adv = (adv - adv.mean()) / (adv.std() + self._eps)  # normalização por minibatch
                log_ratio = dist.log_prob(act_b).sum(-1) - logp_old[idx]
                ratio = log_ratio.exp()
                surr1 = ratio * adv
                surr2 = ratio.clamp(1.0 - self.eps_clip, 1.0 + self.eps_clip) * adv
                if self.dual_clip:
                    clip1 = torch.min(surr1, surr2)
                    clip2 = torch.max(clip1, self.dual_clip * adv)
                    clip_loss = -torch.where(adv < 0, clip2, clip1).mean()
                else:
                    clip_loss = -torch.min(surr1, surr2).mean()

                # ---- crítico ----
                value = self.critic(obs_b)
                if self.value_clip:
                    v_clip = v_old[idx] + (value - v_old[idx]).clamp(-self.eps_clip, self.eps_clip)
                    vf_loss = torch.max((returns[idx] - value).pow(2), (returns[idx] - v_clip).pow(2)).mean()
                else:
                    vf_loss = (returns[idx] - value).pow(2).mean()

                # ---- perda total ----
                ent = dist.entropy().sum(-1).mean()
                loss = clip_loss + self.vf_coef * vf_loss - self.ent_coef * ent

                self.optim.zero_grad()
                loss.backward()
                if self.max_grad_norm is not None:
                    nn.utils.clip_grad_norm_(self._params, self.max_grad_norm)
                self.optim.step()

                with torch.no_grad():
                    stats["loss"].append(loss.item())
                    stats["actor_loss"].append(clip_loss.item())
                    stats["vf_loss"].append(vf_loss.item())
                    stats["ent"].append(ent.item())
                    stats["kl"].append(((ratio - 1) - log_ratio).mean().item())
                    stats["clipfrac"].append(((ratio - 1).abs() > self.eps_clip).float().mean().item())

        return {k: float(np.mean(v)) for k, v in stats.items()}

    # ------------------------------------------------------------------ #
    # Persistência (mesmo formato do SAC: 'actor_state_dict' + 'activation')
    # ------------------------------------------------------------------ #
    def save_model(self, filepath: Path) -> None:
        """Salva apenas o ator (inferência)."""
        filepath.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"actor_state_dict": self.actor.state_dict(), "activation": self.activation, "algo": "ppo"},
            filepath,
        )
        print(f"Model saved successfully to {filepath}")

    def save_checkpoint(self, filepath: Path) -> None:
        """Salva o estado completo de treino (ator, crítico, otimizador, ret_rms)."""
        filepath.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "algo": "ppo",
                "activation": self.activation,
                "actor_state_dict": self.actor.state_dict(),
                "critic_state_dict": self.critic.state_dict(),
                "optim_state_dict": self.optim.state_dict(),
                "ret_rms": {
                    "mean": float(self.ret_rms.mean),
                    "var": float(self.ret_rms.var),
                    "count": float(self.ret_rms.count),
                },
            },
            filepath,
        )
        print(f"Checkpoint saved successfully to {filepath}")

    def load_checkpoint(self, filepath: Path) -> None:
        checkpoint = torch.load(filepath, map_location=self.device)
        self._check_activation(checkpoint)
        self.actor.load_state_dict(checkpoint["actor_state_dict"])
        self.critic.load_state_dict(checkpoint["critic_state_dict"])
        self.optim.load_state_dict(checkpoint["optim_state_dict"])
        rms = checkpoint["ret_rms"]
        self.ret_rms.mean, self.ret_rms.var, self.ret_rms.count = rms["mean"], rms["var"], rms["count"]
        print(f"Checkpoint loaded successfully from {filepath}")

    def _check_activation(self, checkpoint: dict) -> None:
        saved = checkpoint.get("activation")
        if saved is not None and saved.lower() != self.activation:
            raise ValueError(
                f"Ativação do checkpoint ('{saved}') difere da do agente "
                f"('{self.activation}'). Instancie o PPO com activation='{saved}'."
            )

    def load_model(self, filepath: Path) -> None:
        if not filepath.exists():
            print(f"File not found: {filepath}")
            return
        checkpoint = torch.load(filepath, map_location=self.device)
        self._check_activation(checkpoint)
        self.actor.load_state_dict(checkpoint["actor_state_dict"])
        print(f"Model loaded successfully from {filepath}")
