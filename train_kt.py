
import argparse
import gym
import random
import numpy as np
import copy
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.normal import Normal
import d4rl
import os
import csv
import yaml
from Algorithms.DRIPC import DRIPC

# Argument parser for command-line arguments
def parse_args():
    parser = argparse.ArgumentParser(description="Offline training for RL agent")
    parser.add_argument('--config_path', type=str, default=None, help='Path to config YAML file')
    parser.add_argument('--seed', type=int, default=19636, help='Random seed')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--iterations', type=int, default=20000, help='Number of iterations per epoch')
    parser.add_argument('--evals', type=int, default=10, help='Number of evaluations per epoch')
    parser.add_argument('--beta', type=float, default=10, help='Beta value')
    parser.add_argument('--theta', type=float, default=20, help='Theta value')
    parser.add_argument('--decay', type=float, default=0.99, help='Decay value')
    parser.add_argument('--decay_freq', type=int, default=20000, help='Decay value')
    parser.add_argument('--num_critics', type=int, default=5, help='Number of critics')
    parser.add_argument('--env_name', type=str, default='kitchen-mixed-v0', help='Environment name')
    parser.add_argument('--device', type=str, default='cuda:0', help='Device for training')
    parser.add_argument('--save_dir', type=str, default='ktsave', help='Directory to save logs')
    parser.add_argument('--use_min', type=str, default='true', help='Use min for q_values (true/false)')
    parser.add_argument('--use_dropout', type=str, default='false', help='Use dropout in actor (true/false)')
    parser.add_argument('--dropout', type=float, default=0.1, help='Dropout probability for actor hidden layers')
    parser.add_argument('--dropout_p', type=float, default=0.1, help='Dropout probability (alias for dropout)')
    return parser.parse_args()

# Load config from YAML file (returns config dict or None)
def load_config_file(config_path):
    """Load configuration from YAML file"""
    if config_path and os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        print(f"Loaded config from {config_path}")
        # Handle dropout parameter first (support both 'dropout' and 'dropout_p' in config)
        if 'dropout' in config and 'dropout_p' not in config:
            config['dropout_p'] = config['dropout']
        elif 'dropout_p' in config:
            config['dropout'] = config['dropout_p']
        return config
    return None

# Merge config into args, with command line args taking priority
def merge_config(args, config_dict):
    """Merge config dict into args, but preserve command line specified values"""
    import sys
    # Find arguments explicitly set via command line
    cmd_line_args = set()
    for i, arg in enumerate(sys.argv[1:], 1):
        if arg.startswith('--'):
            if '=' in arg:
                key = arg.split('=')[0][2:]
            else:
                key = arg[2:]
            cmd_line_args.add(key)
    
    # Apply config values, but skip those set via command line
    if config_dict:
        for key, value in config_dict.items():
            if hasattr(args, key) and key not in cmd_line_args and key != 'config_path':
                # Convert YAML boolean strings to Python booleans
                if key in ['use_min', 'use_dropout']:
                    if isinstance(value, bool):
                        setattr(args, key, str(value).lower())
                    elif isinstance(value, str):
                        setattr(args, key, value.lower())
                    else:
                        setattr(args, key, str(bool(value)).lower())
                else:
                    setattr(args, key, value)
    
    # Convert string booleans to Python booleans
    if isinstance(args.use_min, str):
        args.use_min = args.use_min.lower() in ('true', '1', 'yes', 'on')
    if isinstance(args.use_dropout, str):
        args.use_dropout = args.use_dropout.lower() in ('true', '1', 'yes', 'on')
    
    # Sync dropout and dropout_p
    if hasattr(args, 'dropout') and hasattr(args, 'dropout_p'):
        if args.dropout != 0.1:  # If dropout was set explicitly
            args.dropout_p = args.dropout
        elif args.dropout_p != 0.1:  # If dropout_p was set explicitly
            args.dropout = args.dropout_p
    
    return args


def save_hyperparameters(save_dir, args):
    with open(os.path.join(save_dir, f"{args.env_name}_seed{args.seed}.txt"), 'w') as file:
        for arg, value in vars(args).items():
            file.write(f"{arg}: {value}\n")



# Load environment and dataset
def load_environment_and_data(env_name):
    env = gym.make(env_name)
    dataset = d4rl.qlearning_dataset(env)
    return env, dataset

# Create CSV logging functions
def write_header(csv_file, csv_header):
    with open(csv_file, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(csv_header)

def append_to_csv(log, csv_file, epoch):
    with open(csv_file, mode='a', newline='') as file:
        writer = csv.writer(file)
        writer.writerow([
            epoch,
            log.get("it", "N/A"),
            log.get("critic_loss", "N/A"),
            log.get("Usa", "N/A"),
            log.get("Us,a,", "N/A"),
            log.get("Qs,a,", "N/A"),
            log.get("Qsa", "N/A"),
            log.get("targetQ", "N/A"),
            log.get("Usa,", "N/A"),
            log.get("actor_loss", "N/A"),
            log.get("return_mean", "N/A"),
            log.get("return_std", "N/A")
        ])

# Main training loop
def main():
    # Parse arguments from command line first
    args = parse_args()
    # Load config from YAML file if provided, then merge (command line args override config)
    config_dict = load_config_file(args.config_path)
    args = merge_config(args, config_dict)

    # Set seed
    seed = args.seed
    offset = 100
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    # Load environment and dataset
    env, dataset = load_environment_and_data(args.env_name)

    # Convert D4RL to replay buffer
    print("Converting data...")
    mean = np.mean(dataset["observations"], 0)
    std = np.std(dataset["observations"], 0) + 1e-3
    states = torch.Tensor((dataset["observations"] - mean) / std)
    actions = torch.Tensor(dataset["actions"])
    rewards = torch.Tensor(dataset["rewards"])
    next_states = torch.Tensor((dataset["next_observations"] - mean) / std)
    dones = torch.Tensor(dataset["terminals"])
    replay_buffer = [states, actions, rewards, next_states, dones]
    print("...data conversion complete")

    # Hyperparameters
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    max_action = env.action_space.high[0]
    beta = args.beta
    higher_bc_period = 0
    num_critics = args.num_critics
    device = args.device
    theta = args.theta
    decay = args.decay
    decay_freq = args.decay_freq
    agent = DRIPC(state_dim, action_dim, max_action, theta, decay=decay, decay_freq=decay_freq, num_critics=num_critics, device=device, use_min=args.use_min, use_dropout=args.use_dropout, dropout_p=args.dropout_p)

    # Define the CSV header and file path
    csv_header = [
        "epoch", "it", "critic_loss", "Usa", "Us,a,", "Qs,a,", "Qsa", "targetQ", "Usa,",
        "actor_loss", "return_mean", "return_std"
    ]
    save_dir = args.save_dir
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # Save hyperparameters to a text file
    save_hyperparameters(save_dir, args)


    csv_file = os.path.join(save_dir, f"{args.env_name}_seed{args.seed}.csv")
    pt_file = os.path.join(save_dir, f"{args.env_name}_seed{args.seed}.pt")


    # Write the header at the beginning
    write_header(csv_file, csv_header)

    # Training #
    epochs = args.epochs
    iterations = args.iterations
    grad_steps = 0
    max_score=0
    evals = args.evals

    for epoch in range(epochs):
        if grad_steps < higher_bc_period:
            log = agent.train_offline(replay_buffer, iterations, beta)
        else:
            log = agent.train_offline(replay_buffer, iterations, beta)
        grad_steps += iterations

        # Evaluation (mean) #
        env.seed(seed + offset)
        scores_norm_mean = []
        for eval in range(evals):
            done = False
            state = env.reset()
            score = 0
            while not done:
                state = (state - mean) / std
                action = agent.choose_action(state)
                state, reward, done, info = env.step(action)
                score += reward
            score_norm = 100 * env.get_normalized_score(score)
            scores_norm_mean.append(score_norm)
        log["return_mean"] = np.mean(scores_norm_mean)
        log["return_std"] = np.std(scores_norm_mean)

        if epoch % 10 == 0:
            ckpt_file = os.path.join(save_dir, f"{args.env_name}_seed{args.seed}_{epoch}.pt")
            agent.save(ckpt_file)

        if np.mean(scores_norm_mean)>max_score:
            max_score=np.mean(scores_norm_mean)
            print("max_score:",max_score)
            agent.save(pt_file)

        # Append the log to the CSV file
        append_to_csv(log, csv_file, epoch)

        print(log)
        print("Epoch", epoch, "Grad steps", grad_steps, "Score Norm (Mean) %.2f" % np.mean(scores_norm_mean))

if __name__ == "__main__":
    main()
