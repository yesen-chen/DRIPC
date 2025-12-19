import os
import math
os.environ["TF_CUDNN_DETERMINISTIC"] = "1"

import wandb
import uuid
import pyrallis
import yaml

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import copy
from functools import partial
from dataclasses import dataclass, asdict
from typing import Dict, Tuple, Any, Callable
from tqdm.auto import trange

from utils.buffer import ReplayBuffer
from utils.common import Metrics, make_env, evaluate, wrap_env
from Algorithms.DRIPC import DRIPC


@dataclass
class Config:
    # wandb params
    project: str = "DRIPC"
    group: str = "DRIPC"
    name: str = "DRIPC"
    # model params
    actor_learning_rate: float = 0.0003
    critic_learning_rate: float = 0.0003
    hidden_dim: int = 256
    actor_n_hiddens: int = 2
    critic_n_hiddens: int = 2
    gamma: float = 0.99
    tau: float = 5e-3
    actor_bc_coef: float = 0.1
    critic_bc_coef: float = 1.0
    actor_ln: bool = False
    critic_ln: bool = True
    policy_noise: float = 0.2
    noise_clip: float = 0.5
    policy_freq: int = 2
    normalize_q: bool = True
    use_tanh: bool = False
    # training params
    dataset_name: str = "pen-human-v1"
    batch_size: int = 256
    num_epochs: int = 40
    num_updates_on_epoch: int = 5000
    normalize_reward: bool = False
    normalize_states: bool = False
    # evaluation params
    eval_episodes: int = 10
    eval_every: int = 1
    # general params
    train_seed: int = 0
    eval_seed: int = 42
    device: str = "cuda"
    # config path for loading from YAML file (use yaml_config_path to avoid conflict with pyrallis reserved word)
    yaml_config_path: str = None

    def __post_init__(self):
        self.name = f"{self.name}-{self.dataset_name}-{str(uuid.uuid4())[:8]}"


def weight_init(m):
    """Custom weight init for Conv2D and Linear layers."""
    if isinstance(m, nn.Linear):
        nn.init.orthogonal_(m.weight.data)
        if hasattr(m.bias, 'data'):
            m.bias.data.fill_(0.0)


class DRIPC(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256, layernorm: bool = True, n_hiddens: int = 3):
        super(DRIPC, self).__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.layernorm = layernorm
        self.n_hiddens = n_hiddens

        # First layer
        layers = [
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim) if layernorm else nn.Identity(),
        ]

        # Hidden layers
        for _ in range(n_hiddens - 1):
            layers += [
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.LayerNorm(hidden_dim) if layernorm else nn.Identity(),
            ]

        # Output layer
        layers += [
            nn.Linear(hidden_dim, action_dim),
            nn.Tanh(),
        ]

        self.net = nn.Sequential(*layers)
        self.apply(weight_init)

    def forward(self, state):
        return self.net(state)


class Critic(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256, layernorm: bool = True, use_tanh: bool = False, n_hiddens: int = 3):
        super(Critic, self).__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.layernorm = layernorm
        self.use_tanh = use_tanh
        self.n_hiddens = n_hiddens

        # First layer takes state + action
        layers = [nn.Linear(state_dim + action_dim, hidden_dim)]

        for i in range(n_hiddens - 1):
            layers += [
                nn.ReLU() if not use_tanh else nn.Tanh(),
                nn.LayerNorm(hidden_dim) if layernorm else nn.Identity(),
                nn.Linear(hidden_dim, hidden_dim),
            ]

        layers += [
            nn.ReLU() if not use_tanh else nn.Tanh(),
            nn.LayerNorm(hidden_dim) if layernorm else nn.Identity(),
            nn.Linear(hidden_dim, 1)
        ]

        self.net = nn.Sequential(*layers)
        self.apply(weight_init)

    def forward(self, state, action):
        state_action = torch.cat([state, action], dim=-1)
        return self.net(state_action).squeeze(-1)


class EnsembleCritic(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256, num_critics: int = 2, layernorm: bool = True, use_tanh: bool = False, n_hiddens: int = 3):
        super(EnsembleCritic, self).__init__()
        self.num_critics = num_critics
        self.critics = nn.ModuleList([
            Critic(state_dim, action_dim, hidden_dim, layernorm, use_tanh, n_hiddens) for _ in range(num_critics)
        ])

    def forward(self, state, action):
        q_values = torch.stack([critic(state, action) for critic in self.critics], dim=0)
        return q_values

    def min_over_ensemble(self, state, action):
        q_values = self.forward(state, action)
        return q_values.min(dim=0)[0]

def AvgL1Norm(x, eps=1e-8):
    return x / x.abs().mean(-1, keepdim=True).clamp(min=eps)

class VectorizedLinear(nn.Module):
    def __init__(self, in_features, out_features, ensemble_size):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.ensemble_size = ensemble_size

        self.weight = nn.Parameter(torch.empty(ensemble_size, in_features, out_features))
        self.bias = nn.Parameter(torch.empty(ensemble_size, 1, out_features))

        self.reset_parameters()

    def reset_parameters(self):
        # default pytorch init for nn.Linear module
        for layer in range(self.ensemble_size):
            nn.init.kaiming_uniform_(self.weight[layer], a=math.sqrt(5))

        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight[0])
        bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # input: [ensemble_size, batch_size, input_size]
        # weight: [ensemble_size, input_size, out_size]
        # out: [ensemble_size, batch_size, out_size]
        return x @ self.weight + self.bias

class Encoder(nn.Module):
    def __init__(self, state_dim, action_dim, num_critics, zs_dim=256, hdim=256, activ=F.relu):
        super(Encoder, self).__init__()

        self.activ = activ
        self.num_critics = num_critics

        # state encoder
        self.zs1 = nn.Linear(state_dim, hdim)
        self.zs2 = nn.Linear(hdim, hdim)
        self.zs3 = nn.Linear(hdim, zs_dim)

        # state-action encoder
        self.zsa1 = VectorizedLinear(zs_dim + action_dim, hdim, num_critics)
        self.zsa2 = VectorizedLinear(hdim, hdim, num_critics)
        self.zsa3 = VectorizedLinear(hdim, zs_dim, num_critics)
        self.zsa4 = VectorizedLinear(hdim, 1, num_critics)

    def zs(self, state):
        zs = self.activ(self.zs1(state))
        zs = self.activ(self.zs2(zs))
        zs = AvgL1Norm(self.zs3(zs))
        return zs

    def zsa(self, zs, action):
        state_action = torch.cat([zs, action], dim=-1)
        state_action = state_action.unsqueeze(0).repeat_interleave(self.num_critics, dim=0)
        zsa = self.activ(self.zsa1(state_action))
        zsa = self.activ(self.zsa2(zsa))
        zsa = self.zsa3(zsa)
        return zsa

def update_encoder(
        encoder: nn.Module,
        fixed_encoder: nn.Module,
        batch: Dict[str, torch.Tensor],
        encoder_optimizer: torch.optim.Optimizer,
        device: str,
        tau: float,
) -> Tuple[Dict[str, float], nn.Module]:
    encoder.train()

    states = torch.tensor(batch["states"], device=device, dtype=torch.float32)
    actions = torch.tensor(batch["actions"], device=device, dtype=torch.float32)
    next_states = torch.tensor(batch["next_states"], device=device, dtype=torch.float32)
    with torch.no_grad():
        next_zs = fixed_encoder.zs(next_states)
    zs = encoder.zs(states)
    pred_zs = encoder.zsa(zs, actions)
    next_zs=next_zs.unsqueeze(0).repeat_interleave(10, dim=0)

    encoder_loss = F.mse_loss(pred_zs, next_zs)
    encoder_optimizer.zero_grad()
    encoder_loss.backward()
    encoder_optimizer.step()

    std_zs=torch.mean(torch.std(pred_zs, dim=0),dim=1)

    for param, target_param in zip(encoder.parameters(), fixed_encoder.parameters()):
        target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)

    return encoder_loss.item(), fixed_encoder,std_zs


def update_actor(
        actor: nn.Module,
        actor_target: nn.Module,
        critic: nn.Module,
        batch: Dict[str, torch.Tensor],
        actor_optimizer: torch.optim.Optimizer,
        beta: float,
        tau: float,
        normalize_q: bool,
        device: str,
        total_it: int,
        decay_freq: int=20000,
        decay: float=0.99,
        bc_ratio: float=1.0,
) -> Tuple[Dict[str, float], nn.Module]:
    actor.train()


    states = torch.tensor(batch["states"], device=device, dtype=torch.float32)
    actions = torch.tensor(batch["actions"], device=device, dtype=torch.float32)

    actor_actions = actor(states)

    #bc_penalty = ((actor_actions - actions) ** 2).sum(-1)

    q_values = critic.min_over_ensemble(states, actor_actions)
    q_values_in = critic.min_over_ensemble(states, actions)
    q_values_in = q_values_in / q_values.abs().mean().detach()
    

    bc_loss = ((actor_actions - actions) ** 2).sum(-1)
    q_bc_loss=((q_values_in - (q_values/q_values.abs().mean().detach())) ** 2).sum(-1)
    
    lmbda = 1.0
    if normalize_q:
        lmbda = 1.0 / torch.abs(q_values).mean().detach()
        
        

    #loss = (beta * bc_penalty - lmbda * q_values).mean()
    loss = (-lmbda * q_values + beta * bc_ratio * bc_loss + beta * (1 - bc_ratio) * q_bc_loss).mean()

    actor_optimizer.zero_grad()
    loss.backward()
    actor_optimizer.step()

    # Always update target networks (like in original jax code)
    for target_param, param in zip(actor_target.parameters(), actor.parameters()):
        target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)

    # Logging
    random_actions = torch.randn_like(actions)
    random_bc_penalty = ((random_actions - actions) ** 2).sum(-1).mean()
    action_mse = ((actor_actions - actions) ** 2).mean()

    metrics = {
        "actor_loss": loss.item(),
        "bc_mse_policy": bc_loss.mean().item(),
        "bc_mse_random": random_bc_penalty.item(),
        "action_mse": action_mse.item()
    }

    return metrics, actor_target


def update_critic(
        actor: nn.Module,
        critic: nn.Module,
        critic_target: nn.Module,
        batch: Dict[str, torch.Tensor],
        critic_optimizer: torch.optim.Optimizer,
        gamma: float,
        beta: float,
        tau: float,
        policy_noise: float,
        noise_clip: float,
        device: str,
        std_zs: torch.Tensor,
) -> Tuple[Dict[str, float], nn.Module]:
    critic.train()

    states = torch.tensor(batch["states"], device=device, dtype=torch.float32)
    actions = torch.tensor(batch["actions"], device=device, dtype=torch.float32)
    rewards = torch.tensor(batch["rewards"], device=device, dtype=torch.float32)
    next_states = torch.tensor(batch["next_states"], device=device, dtype=torch.float32)
    dones = torch.tensor(batch["dones"], device=device, dtype=torch.float32)
    next_actions = torch.tensor(batch["next_actions"], device=device, dtype=torch.float32)
    mc_returns = torch.tensor(batch['mc_returns'], device=device, dtype=torch.float32)
    #print(rewards)

    with torch.no_grad():
        next_actor_actions = actor(next_states)
        noise = torch.clamp(
            torch.randn_like(next_actor_actions) * policy_noise,
            -noise_clip,
            noise_clip,
        )
        next_actor_actions = torch.clamp(next_actor_actions + noise, -1, 1)

        next_q = critic_target.min_over_ensemble(next_states, next_actor_actions)
        next_q = next_q - beta * std_zs.detach()
        #target_q = torch.maximum(rewards + (1 - dones) * gamma * next_q, mc_returns)
        target_q = rewards + (1 - dones) * gamma * next_q

    current_q = critic(states, actions)
    q_min = current_q.min(0).values.mean()

    loss = ((current_q - target_q.unsqueeze(0)) ** 2).mean(1).sum(0)

    critic_optimizer.zero_grad()
    loss.backward()
    critic_optimizer.step()

    # Update target networks
    for target_param, param in zip(critic_target.parameters(), critic.parameters()):
        target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)

    metrics = {
        "critic_loss": loss.item(),
        "q_min": q_min.item(),
        "beta * std_zs": (beta * std_zs.detach()).mean().item(),
        "target_q": target_q.mean().item(),
    }

    return metrics, critic_target


def update_td3(
        actor: nn.Module,
        actor_target: nn.Module,
        critic: nn.Module,
        critic_target: nn.Module,
        encoder: nn.Module,
        fixed_encoder: nn.Module,
        batch: Dict[str, torch.Tensor],
        actor_optimizer: torch.optim.Optimizer,
        critic_optimizer: torch.optim.Optimizer,
        encoder_optimizer: torch.optim.Optimizer,
        gamma: float,
        actor_bc_coef: float,
        critic_bc_coef: float,
        tau: float,
        policy_noise: float,
        noise_clip: float,
        normalize_q: bool,
        device: str,
        total_it: int,
        decay_freq: int,
        decay: float,
        bc_ratio: float,
):
    #Update encoder
    encoder_loss, fixed_encoder,std_zs = update_encoder(
        encoder, fixed_encoder, batch, encoder_optimizer,
        device, tau
    )


    # Update critic
    critic_metrics, critic_target = update_critic(
        actor_target, critic, critic_target, batch, critic_optimizer,
        gamma, critic_bc_coef, tau, policy_noise, noise_clip, device, std_zs
    )

    # Update actor
    actor_metrics, actor_target = update_actor(
        actor, actor_target, critic, batch, actor_optimizer,
        actor_bc_coef, tau, normalize_q, device, total_it, decay_freq, decay, bc_ratio
    )

    return {**critic_metrics, **actor_metrics}, actor_target, critic_target


def update_td3_no_actor_update(
        actor: nn.Module,
        actor_target: nn.Module,
        critic: nn.Module,
        critic_target: nn.Module,
        encoder: nn.Module,
        fixed_encoder: nn.Module,
        batch: Dict[str, torch.Tensor],
        critic_optimizer: torch.optim.Optimizer,
        gamma: float,
        encoder_optimizer: torch.optim.Optimizer,
        critic_bc_coef: float,
        tau: float,
        policy_noise: float,
        noise_clip: float,
        device: str,
):
    #Update encoder
    encoder_loss, fixed_encoder,std_zs = update_encoder(
        encoder, fixed_encoder, batch, encoder_optimizer,
        device, tau
    )

    # Update critic only
    critic_metrics, critic_target = update_critic(
        actor_target, critic, critic_target, batch, critic_optimizer,
        gamma, critic_bc_coef, tau, policy_noise, noise_clip, device, std_zs
    )

    return critic_metrics, actor_target, critic_target


def action_fn(actor: nn.Module, device: str) -> Callable:
    def _action_fn(params, obs: np.ndarray) -> np.ndarray:
        # params is ignored in torch version (actor is already passed)
        obs_tensor = torch.tensor(obs, device=device, dtype=torch.float32)
        with torch.no_grad():
            action = actor(obs_tensor).cpu().numpy()
        return action
    return _action_fn


def load_config_from_yaml(config: Config) -> Config:
    """
    Load configuration from YAML file and update config object.
    Command line arguments (via pyrallis) will override YAML config values.
    Priority: Command line > YAML config > Default values
    """
    if config.yaml_config_path and os.path.exists(config.yaml_config_path):
        # Save current config values (these are from command line or defaults)
        current_config = {k: getattr(config, k) for k in config.__dataclass_fields__.keys()}
        
        # Load YAML config
        with open(config.yaml_config_path, 'r') as f:
            yaml_config = yaml.safe_load(f)
        
        # Apply YAML values first (they serve as defaults)
        for key, value in yaml_config.items():
            if hasattr(config, key) and key != 'yaml_config_path':
                setattr(config, key, value)
        
        # Restore command line specified values (command line overrides YAML)
        # We detect command line args by checking sys.argv
        import sys
        cmd_line_args = set()
        for i, arg in enumerate(sys.argv[1:], 1):
            if arg.startswith('--'):
                if '=' in arg:
                    key = arg.split('=')[0][2:]
                    cmd_line_args.add(key)
                elif i + 1 < len(sys.argv) and not sys.argv[i + 1].startswith('--'):
                    key = arg[2:]
                    cmd_line_args.add(key)
                else:
                    # Boolean flag
                    key = arg[2:]
                    cmd_line_args.add(key)
        
        # Restore command line specified values
        for key in cmd_line_args:
            if key in current_config and key != 'yaml_config_path':
                setattr(config, key, current_config[key])
        
        print(f"Loaded config from {config.yaml_config_path}")
        if cmd_line_args:
            print(f"Command line overrides: {', '.join(cmd_line_args - {'yaml_config_path'})}")
    return config


@pyrallis.wrap()
def main(config: Config):
    # Load config from YAML file if yaml_config_path is provided
    # Command line arguments will override YAML config values
    config = load_config_from_yaml(config)
    
    dict_config = asdict(config)
    dict_config["mlc_job_name"] = os.environ.get("PLATFORM_JOB_NAME")

    # wandb.init(
    #     config=dict_config,
    #     project=config.project,
    #     group=config.group,
    #     name=config.name,
    #     id=str(uuid.uuid4()),
    # )
    # wandb.mark_preempting()

    buffer = ReplayBuffer()
    buffer.create_from_d4rl(config.dataset_name, config.normalize_reward, config.normalize_states, discount=config.gamma)

    if config.device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU")
        device = torch.device("cpu")
    else:
        device = torch.device(config.device)
    print(f"Using device: {device}")

    eval_env = make_env(config.dataset_name, seed=config.eval_seed)
    eval_env = wrap_env(eval_env, buffer.mean, buffer.std)
    init_state = buffer.data["states"][0][None, ...]
    init_action = buffer.data["actions"][0][None, ...]

    actor = DRIPC(
        state_dim=init_state.shape[-1],
        action_dim=init_action.shape[-1],
        hidden_dim=config.hidden_dim,
        layernorm=config.actor_ln,
        n_hiddens=config.actor_n_hiddens,
    ).to(device)

    actor_target = DRIPC(
        state_dim=init_state.shape[-1],
        action_dim=init_action.shape[-1],
        hidden_dim=config.hidden_dim,
        layernorm=config.actor_ln,
        n_hiddens=config.actor_n_hiddens,
    ).to(device)
    actor_target.load_state_dict(actor.state_dict())

    critic = EnsembleCritic(
        state_dim=init_state.shape[-1],
        action_dim=init_action.shape[-1],
        hidden_dim=config.hidden_dim,
        num_critics=2,
        layernorm=config.critic_ln,
        n_hiddens=config.critic_n_hiddens,
        use_tanh=config.use_tanh
    ).to(device)

    critic_target = EnsembleCritic(
        state_dim=init_state.shape[-1],
        action_dim=init_action.shape[-1],
        hidden_dim=config.hidden_dim,
        num_critics=2,
        layernorm=config.critic_ln,
        n_hiddens=config.critic_n_hiddens,
        use_tanh=config.use_tanh
    ).to(device)
    critic_target.load_state_dict(critic.state_dict())

    encoder = Encoder(init_state.shape[-1], init_action.shape[-1],10, 256, 256).to(device)
    fixed_encoder = copy.deepcopy(encoder)
    
    encoder_optimizer = torch.optim.Adam(encoder.parameters(), lr=3e-4)
    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=config.actor_learning_rate)
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=config.critic_learning_rate)

    # metrics for logging
    bc_metrics_to_log = [
        "critic_loss", "q_min", "actor_loss", "batch_entropy",
        "bc_mse_policy", "bc_mse_random", "action_mse"
    ]

    total_it = 0
    decay_freq = 20000
    decay = 0.99
    bc_ratio = 1.0

    for epoch in trange(config.num_epochs, desc="DRIPC Epochs"):
        # Reset metrics for each epoch
        epoch_metrics = {metric: [] for metric in bc_metrics_to_log}

        for update_idx in range(config.num_updates_on_epoch):
            # Sample batch without jax key (torch version)
            indices = np.random.randint(0, buffer.size, size=config.batch_size)
            batch = {k: np.array(v[indices]) for k, v in buffer.data.items()}

            # Choose update function based on policy_freq (like jax.lax.cond in original)
            update_actor_flag = (update_idx % config.policy_freq == 0)

            total_it += 1
            if total_it % decay_freq == 0:
                bc_ratio = bc_ratio * decay
                print("bc_ratio", bc_ratio)
            if update_actor_flag:
                batch_metrics, actor_target, critic_target = update_td3(
                    actor, actor_target, critic, critic_target, encoder, fixed_encoder, batch,
                    actor_optimizer, critic_optimizer, encoder_optimizer,
                    config.gamma, config.actor_bc_coef, config.critic_bc_coef,
                    config.tau, config.policy_noise, config.noise_clip,
                    config.normalize_q, device, total_it, decay_freq, decay, bc_ratio
                )
            else:
                batch_metrics, actor_target, critic_target = update_td3_no_actor_update(
                    actor, actor_target, critic, critic_target, encoder, fixed_encoder, batch,
                    critic_optimizer,
                    config.gamma,encoder_optimizer, config.critic_bc_coef,
                    config.tau, config.policy_noise, config.noise_clip,
                    device
                )

            # Accumulate metrics
            for key in batch_metrics:
                if key in epoch_metrics:
                    epoch_metrics[key].append(batch_metrics[key])

        # Log mean over epoch for each metric
        mean_metrics = {f"DRIPC/{k}": np.mean(v) for k, v in epoch_metrics.items() if v}
        #wandb.log({"epoch": epoch, **mean_metrics})

        if epoch % config.eval_every == 0 or epoch == config.num_epochs - 1:
            eval_returns, success_rate = evaluate(eval_env, actor, action_fn(actor, device), config.eval_episodes,
                                        seed=config.eval_seed)
            normalized_score = eval_env.get_normalized_score(eval_returns) * 100.0
            # wandb.log({
            #     "epoch": epoch,
            #     "eval/return_mean": np.mean(eval_returns),
            #     "eval/return_std": np.std(eval_returns),
            #     "eval/normalized_score_mean": np.mean(normalized_score),
            #     "eval/normalized_score_std": np.std(normalized_score)
            # })
            print(f"Epoch {epoch} eval return mean: {np.mean(eval_returns)}")
            print(f"Epoch {epoch} eval return std: {np.std(eval_returns)}")
            print(f"Epoch {epoch} eval normalized score mean: {np.mean(normalized_score)}")
            print(f"Epoch {epoch} eval normalized score std: {np.std(normalized_score)}")
            print(f"batch_metrics: {batch_metrics}")


if __name__ == "__main__":
    main()
