# Import Libraries
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
import argparse
import csv
import json
import os
import subprocess
import sys

from collections import deque
from typing import cast
from gymnasium.envs.classic_control.cartpole import CartPoleEnv
from gymnasium.spaces import Discrete, Box
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
from statistics import mean, stdev
from tempfile import NamedTemporaryFile
from uuid import uuid4

"""

Overview of entire prototype:

Project:
Change-aware policy updates for computationally efficient
reinforcement learning in dynamic environments.

Question to tackle:
Can change-aware policy updates reduce computation   
while preserving adaptation speed in non-stationary & dynamic environments?

Solutions to potentially tackle problem (?):
1. Induce a sudden transition dynamic shift

non-stationary wrapper that triggers an abrupt physical change at 
episode 60—increasing pole mass by 3.5 times and gravity by 1.5 times

2. ...

Control Environment:
Gymnasium CartPole-v1 (mass, center of mass, inertia)

Learning Algorithm:
Deep Q-Network (DQN)

Short Descriptions for PROOF OF CONCEPTS:

PoC 1 - Pure Online Learning
    The agent learns through direct interaction with the
    environment. Includes fixed-frequency and change-aware
    policy update strategies.

PoC 2 - Pure Offline Learning
    The agent learns from a fixed dataset collected before
    policy training. No online interaction occurs during
    the training stage.

PoC 3 - Hybrid Offline-Online Learning
    The agent first learns from a fixed offline dataset,
    then continues learning through online interaction.
    
Limitations:

PoC 1 - Pure Online Learning
    Does not account for execution runtime,
    May take up long time to complete all steps
    
PoC 2 - Pure Offline Learning
    Adaptability of agent may depend entirely on
    performance of agent
    
PoC 3 - Hybrid Learning
    An extension of PoC 2, if PoC 2 is invalid then PoC 3 will
    not be able to produce desired output

SHARED COMPONENTS:

    1. NonStationaryEnvironment
    2. ReplayBuffer
    3. DynamicsPredictor
    4. QNetwork
    5. DQNAgent

EVALUATION:

    1. Cumulative reward
    2. Number of policy updates
    3. Performance under stable dynamics
    4. Performance after environmental changes
    5. Training time (to be implemented)

---------------------------------------------======
"""

# Set random seeds for reproductibility
SEED = 42                   # Fixed integer seed value for reproducibility
torch.manual_seed(SEED)     # Pseudo-random number generator from PyTorch
np.random.seed(SEED)        # pseudo-random number generator for uniform array operations
random.seed(SEED)           # Standard deterministic choice and sampling

# Code is based on NVIDIA GPU so,
# Check if an NVIDIA CUDA-enabled GPU is accessible; if so, assign device to "cuda", otherwise fallback to "cpu".
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. Control Group (Non-stationary Environment)
class NonStationaryEnvironment(gym.Wrapper):
    # Simulates environmental change
    def __init__(self, env):
        super().__init__(env)       # Store environment in self.env
        self.is_shifted = False     # Check for whether environmental shift occurred
    
    def trigger_shift(self, masspole_factor=4.0, gravity_factor=1.5):
    # Change environment parameters to simulate non-stationarity transition dynamic
        unstationary = cast(CartPoleEnv, self.unwrapped)

        unstationary.masspole *= masspole_factor                                    # Scale the mass of the pole by the specified multiplier
        unstationary.total_mass = unstationary.masscart + unstationary.masspole     # Recalculate total mass 
        unstationary.polemass_length = unstationary.masspole * unstationary.length  # Recalculate Center of mass
        unstationary.gravity *= gravity_factor                                      # Increase gravitational acceleration constant

        self.is_shifted = True  # Set shifted flag to True

        # Print nonstationary environmental change notice to output terminal
        print(
            f"\n[Environment Shift Triggered]: "
            f"masspole x{masspole_factor}, gravity x{gravity_factor}"
        )
    
    # Function to reset environment state while keeping environmental changes (mass, gravity) made in last episode
    def reset(self, *, seed=None, options=None):
        # Reset environment to initial state without original dynamics
        # Environmental changes persist across episodes
        return self.env.reset(seed=seed, options=options)
        
        
# 2. Replay buffer for Offline and Online learning

# Experience Replay Buffer that stores (state, action, reward, next_state, done)
class ReplayBuffer:
    # Initialize buffer with max capacity
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)
    
    # Append tuple into the buffer
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state,action, reward, next_state, done))
    
    # Sample a mini-batch uniformly at random for gradient-based training
    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)              # Select random elements from deque
        states, actions, rewards, next_states, dones = zip(*batch)  # Unzip list of tuples into five separate tuples
        
        # Convert each component to PyTorch tensors and move them to the designated computing device (CPU or GPU)
        return (torch.FloatTensor(np.array(states)).to(device), 
                torch.LongTensor(actions).unsqueeze(1).to(device),
                torch.FloatTensor(rewards).unsqueeze(1).to(device),
                torch.FloatTensor(np.array(next_states)).to(device),
                torch.FloatTensor(dones).unsqueeze(1).to(device))
    
    # Return the current number of transitions stored
    def __len__(self):
        return len(self.buffer)

# 3. Environmental Dynamics Predictor
class DynamicsPredictor(nn.Module):
    # Initialisation
    def __init__(self, state_dim, action_dim):
        super().__init__()
        # Input is concatenated
        # Output is predicted as next state vector
        self.net = nn.Sequential(
            nn.Linear(state_dim + action_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, state_dim)
        )
        self.action_dim = action_dim    # Store action dimensionality
        
    # Conversion of categorical data into binary vectors (0, 1)
    # One-hot encode discrete actions
    def forward(self, state, action):
        a_one_hot = torch.zeros(action.shape[0], self.action_dim, device=action.device)
        a_one_hot.scatter_(1, action, 1.0)
        x = torch.cat([state, a_one_hot], dim=-1)
        return self.net(x)
    
    # Evaluates how poorly the predictor models the observed transition
    # Error signal indicates distribution shift
    def compute_residual_error(self, state, action, next_state):
        # Disable gradient tracking to conserve memory and compute during evaluation
        with torch.no_grad():
            s_t = torch.FloatTensor(state).unsqueeze(0).to(device)
            a_t = torch.LongTensor([[action]]).to(device)
            s_tp1 = torch.FloatTensor(next_state).unsqueeze(0).to(device)
            pred_next_state = self.forward(s_t, a_t)                        # Predict next state using forward pass.
            err = torch.mean((pred_next_state - s_tp1) ** 2).item()         # Caculate MSE for prediction and evironment's true transition
        return err
    
# Q-network & Deep Q-Learning Agent
# Q-Network mapping state observations to predicted action-values Q(s, a)
class QNetwork(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),  # Input layer accepting continuous observation vector
            nn.ReLU(),                  # Activation
            nn.Linear(128, 128),        # Hidden layer
            nn.ReLU(),                  # Activation
            nn.Linear(128, action_dim)  # Output layer emitting a scalar Q-value for every discrete action
        )
        
    def forward(self, x):
        return self.net(x)

# Complete DQN Agent handling action selection, Q-value estimation, and target network synchronization
class DQNAgent:
    # Initialise everything required
    def __init__(self, state_dim, action_dim, gamma=0.99, lr=1e-3):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma

        self.q_net = QNetwork(state_dim, action_dim).to(device)         # Policy Network
        self.target_net = QNetwork(state_dim, action_dim).to(device)    # Target Network
        self.target_net.load_state_dict(self.q_net.state_dict())        # Initialize target network with same intial weights as policy network 
        
        # Adam optimizer managing gradient updates for behavior network weights
        self.optimizer = optim.Adam(self.q_net.parameters(), lr=lr)
        # tracks the total number of gradient descent policy updates performed
        self.total_policy_updates = 0
        
    # Epsilon-greedy action selection
    # Exploration for agent
    def select_action(self, state, epsilon = 0.05):
        # pick an action completely at random with probability epsilon
        if random.random() < epsilon:
            return random.randint(0, self.action_dim - 1)
        
        # Choose greedy action with highest predicted Q-value
        with torch.no_grad():
            s = torch.FloatTensor(state).unsqueeze(0).to(device)
            q_values = self.q_net(s)
            return torch.argmax(q_values, dim=1).item()
    
    def update_policy(self, buffer, batch_size = 64):
        # Set limiter for memory consumption
        # Do not perform an update if buffer contains fewer transitions than the mini-batch size
        if len(buffer) < batch_size: 
            return 0.0
        
        states, actions, rewards, next_states, dones = buffer.sample(batch_size)
        
        # Standard DQN update
        # Compute target Q-values using the Bellman Optimality Equation
        with torch.no_grad():
            max_next_q = self.target_net(next_states).max(1, keepdim = True)[0]
            target_q = rewards + (1 -dones) * self.gamma * max_next_q
            
        current_q = self.q_net(states).gather(1, actions)
        loss = nn.MSELoss()(current_q, target_q)            # MSE calculation between Q-values & Bellman targets
        
        self.optimizer.zero_grad()      # Clear accumulated gradients from previous step
        loss.backward()                 # Backpropagate loss gradients through behavior network weights
        self.optimizer.step()           # Update behavior network weights using Adam optimizer
        
        self.total_policy_updates += 1
        return loss.item()
    
    # Hard copy behavior network parameters into target network
    def sync_target(self):
        self.target_net.load_state_dict(self.q_net.state_dict())
    
# Offline Data Collection
# Collects transitions using a purely exploratory (random) policy to form a static offline dataset.
def collect_offline_dataset(env, target_transitions = 10000):
    print(f"\nCollecting {target_transitions} offline transistions...")     # Notice for collection of offline transitions
    buffer = ReplayBuffer(capacity = target_transitions + 1000)
    # Reset environment to get starting state observation
    obs, _ = env.reset(seed=SEED)
    
    # Loop until the specified number of transitions has been collected
    for _ in range(target_transitions):
        # Random Exploration policy
        action = env.action_space.sample()                              # Sample a random uniform action from the action space
        next_obs, reward, terminated, truncated, _ = env.step(action)   # Execute action in environment to receive step transition
        done = terminated or truncated                                  # Store transition tuple into the offline buffer
        buffer.push(obs, action, reward, next_obs, done)                # If episode ends, reset environment; otherwise, progress to next observation
        if done:
            obs, _ = env.reset()
        else:
            obs = next_obs
    
    print("Offline dataset collected successfully.")
    return buffer                                           # Return populated offline buffer

# Train a DQN agent using previously collected dataset.
# The agent does not interact with the environment here, it only samples existing transitions from the repla buffer
def train_offline_agent(agent, offline_buffer, training_steps=3000):
    print("\nStarting offline policy training...")
    
    # Run offline optimization loop for a fixed number of gradient update steps
    for step in range(training_steps):
        # Sample a batch and update the policy
        agent.update_policy(offline_buffer)
        
        # Synchronise the target network periodically
        if (step + 1) % 100 == 0:           # Every 100 steps
            agent.sync_target()
            
        # Display training progress
        if (step + 1) % 500 == 0:           # Every 500 Steps
            print(
                f"Offline Training Step: "
                f"{step + 1}/{training_steps} | "
                f"Policy Updates: {agent.total_policy_updates}"
            )
            
    print("Offline policy training completed")
    # Return the trained agent
    return agent

# Evaluate a trained agent without updating its policy
# The agent select actions using its learned Q-network, no replay-buffer training or gradient updates occur
def evaluate_agent(agent, env_name="CartPole-v1", episodes=10, shifted=False):
    base_env = gym.make(env_name)
    env = NonStationaryEnvironment(base_env)
    
    # Apply environmental change when testing shifted dynamics
    if shifted: 
        env.trigger_shift(masspole_factor=3.5, gravity_factor=1.5)
        
    # List to track cumulative rewards for each evaluation episode
    evaluation_rewards = []
    
    # Run evaluation across designated number of episodes
    for ep in range(episodes):
        # Reset environment with a deterministic seed offset per episode
        obs, _ = env.reset(seed=SEED + ep)
        done = False 
        ep_reward = 0.0
        
        # Run episode until termination
        while not done:
            # Epsilon = 0 means the agent uses its learned policy
            action = agent.select_action(obs, epsilon=0.0)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            # Transition to next observation and accumulate reward
            obs = next_obs
            ep_reward += float(reward)
            
        # Store total episode reward
        evaluation_rewards.append(ep_reward)

    # Close environment to release resources
    env.close()
    
    # Print formatted evaluation summary
    average_reward = float(np.mean(evaluation_rewards))
    
    print(
        f"Evaluation Average Reward: {average_reward:.2f}"
        f"({'Shifted' if shifted else 'Stable'} Environment)"
    )
    
    # Return reward history and calculated mean
    return evaluation_rewards, average_reward

#------------------------------------------------------------------------------------
# Proof of Concepts (PoCs)

# Proof 1: Pure Online Learning (Control Group)
# Compares standard fixed-frequency updates vs. change-aware adaptive updates from scratch
# Compares fixed-frequency and change-aware policy updates to reduce unnecessary learning updates **
# Throttling updates during stable dynamics (skipping ~75% of updates) and boosting them during dynamic shifts can match the adaptation recovery of fixed updates with significantly fewer gradient steps?
# At episode 60, the environment's mass and gravity are altered to create non-stationary dynamics
# A maximum of 20,000 episodes are recorded, though it wont be fully used as the goal is to reduce the number of policy updates

# Basically, it checks if throttling or boosting during environmental shifts can reduce gradient steps
# Change CartPole's total mass, center of mass & inertia to simulate adaptability **
# Goal is to reduce policy updates
# Limitation is it does not account for execution time, might take a long time to complete all episodes

def run_poc1_pure_online(env_name="CartPole-v1", episodes=120, change_aware=False):

    # Reset random seeds for reproducibility
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    base_env = gym.make(env_name)
    env: NonStationaryEnvironment = NonStationaryEnvironment(base_env)

    # Set seeds for reproducibility
    env.action_space.seed(SEED)

    observation_space = cast(Box, env.observation_space)

    # Guard clause against malformed observation spaces
    if observation_space.shape is None:
        raise ValueError("Expected a fixed-shape observation space.")

    state_dim = observation_space.shape[0]
    action_dim = cast(Discrete, env.action_space).n

    # Initialize online DQN agent
    agent = DQNAgent(state_dim, action_dim)
    online_buffer = ReplayBuffer(capacity=20000)    # Store experinces gathered in online replay buffer

    # Only use the dynamics predictor for the change-aware approach
    # Dynamics Predictor Model to Track Environmental Changes
    if change_aware:
        dynamics_predictor = DynamicsPredictor(state_dim, action_dim).to(device)
        dyn_optimizer = optim.Adam(dynamics_predictor.parameters(), lr=1e-3)

    # Epsilon-greedy exploration parameters
    epsilon = 1.0       # Start with 100% random exploration
    eps_decay = 0.98    # Multiplicative decay rate per episode
    min_eps = 0.05      # Exploration floor (minimum 5% exploration)

    # Log list of cumulative rewards across episodes
    rewards_history = []

    error_threshold = 0.08      # Threshold for residual prediction error to classify an environmental change
    detector_warmup_steps = 500 # Number of initial steps
    total_steps = 0             # Global environment interaction step counter

    # Main online training loop across episodes
    for ep in range(episodes):

        # Trigger non-stationary shift at episode 60
        if ep == 60:
            env.trigger_shift(masspole_factor=3.5, gravity_factor=1.5)

        # Seed the first episode to enforce identical start across runs
        if ep == 0:
            obs, _ = env.reset(seed=SEED)
        else:
            obs, _ = env.reset()

        ep_reward = 0.0
        done = False

        # Step-level interaction loop within an episode
        while not done:
            # Select action via epsilon-greedy strategy
            action = agent.select_action(obs, epsilon)

            # Step the environment with chosen action
            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            # Store transition in live online replay buffer
            online_buffer.push(obs, action, reward, next_obs, done)

            total_steps += 1

            # Change-aware policy update scheduling
            if change_aware:

                # Calculate prediction error before training predictor
                pred_error = dynamics_predictor.compute_residual_error(
                    obs, action, next_obs
                )

                # Train dynamics model online
                s_t = torch.FloatTensor(obs).unsqueeze(0).to(device)
                a_t = torch.LongTensor([[action]]).to(device)
                s_tp1 = torch.FloatTensor(next_obs).unsqueeze(0).to(device)

                dyn_optimizer.zero_grad()

                # Calculate MSE loss
                dyn_loss = nn.MSELoss()(
                    dynamics_predictor(s_t, a_t),
                    s_tp1
                )

                dyn_loss.backward()
                dyn_optimizer.step()

                # Give the predictor time to learn normal dynamics
                if total_steps <= detector_warmup_steps:

                    # Continue normal policy learning during warmup
                    agent.update_policy(online_buffer)

                # Adjust policy updates according to prediction error
                elif pred_error > error_threshold:

                    for _ in range(2):
                        agent.update_policy(online_buffer)
                
                # Low prediction error throttles updates to 25% frequency (saves 75% computational updates)
                elif random.random() < 0.25:

                    agent.update_policy(online_buffer)

            else:

                # Control group: update policy every step
                agent.update_policy(online_buffer)

            # Advance state and accumulate reward
            obs = next_obs
            ep_reward += float(reward)

        # Epsilon decay
        epsilon = max(min_eps, epsilon * eps_decay)

        # Synchronize target network every 5 episodes
        if ep % 5 == 0:
            agent.sync_target()

        rewards_history.append(ep_reward)

    print(
        f"\nPoC 1 Completed."
        f"\nApproach: {'Change-aware' if change_aware else 'Fixed-frequency'}"
        f"\nTotal Policy Updates: {agent.total_policy_updates}"
        f"\nFinal Average Reward: {np.mean(rewards_history[-10:]):.2f}"
    )

    env.close()     # Clean up environment

    # Return logged episode rewards and total policy updates executed
    return rewards_history, agent.total_policy_updates

#------------------------------------------------------------------------------------
# Proof 2: Pure Offline Learning
# The agent learns from a fixed dataset without interacting with the environment during policy training.
# Dataset collection gathers 10,000 transitions across as many episodes as needed.
# Dataset collection will be a factor for having different results in output summary
# After 10000 transitions in offline fixed dataset, an additional training of 10000 more transitions are used to determine final adaptability of agent
# After 3000 more policy updates, the nonstationary environmental shift is applied to evaluate ethe average reward in a shifted environment

# A static dataset of 10,000 transitions is pre-collected using an exploratory policy. The DQN agent is then trained for 3,000 gradient steps strictly on this replay buffer with zero live environment interaction
# Goal is to check if an offline trained agent can handle nominal and shifted physics without environmental feedback
# Limitation might be targeted at adaptibility of agent, and execution time of dataset collection

def run_poc2_pure_offline(env_name="CartPole-v1", dataset_size=10000, training_steps=3000, evaluation_episodes=10) :
    # Collect offline dataset
    collection_env = gym.make(env_name)
    collection_env.action_space.seed(SEED)
    
    offline_buffer = collect_offline_dataset(collection_env, target_transitions=dataset_size)
    
    collection_env.close()
    
    # Create a temporary environment to obtain the input dimensions
    dimension_env = gym.make(env_name)

    observation_space = cast(Box, dimension_env.observation_space)

    if observation_space.shape is None:
        raise ValueError("Expected a fixed-shape observation space.")

    state_dim = observation_space.shape[0]
    action_dim = cast(Discrete, dimension_env.action_space).n

    dimension_env.close()
    
    # Initialize DQN Agent
    agent = DQNAgent(state_dim, action_dim)
    action_dim = 2
    
    agent = DQNAgent(state_dim, action_dim)
    
    # Train exclusively on the offline dataset
    agent = train_offline_agent(agent, offline_buffer, training_steps=training_steps)
    
    # Evaluate the trained agent under Original environment dynamics
    stable_rewards, stable_average = evaluate_agent(agent, env_name=env_name, episodes=evaluation_episodes, shifted=False)
    
    # Evaluate under changed/shifted environment dynamics
    shifted_rewards, shifted_average = evaluate_agent(agent, env_name=env_name, episodes=evaluation_episodes, shifted=True)
    
    print("\nPoC 2 Results")
    print(f"Dataset Transitions: {len(offline_buffer)}")
    print(f"Policy Updates: {agent.total_policy_updates}")
    print(f"Stable Average Reward : {stable_average: .2f}")
    print(f"Shifted Average Reward: {shifted_average:.2f}")
    
    return {
        "agent": agent,
        "stable_rewards": stable_rewards,
        "shifted_rewards": shifted_rewards,
        "policy_updates": agent.total_policy_updates,
        "stable_average": stable_average,
        "shifted_average": shifted_average
        
    }
    
#------------------------------------------------------------------------------------
# Proof 3: Hybrid Offline-Online Learning
# Same process as PoC2, slight changes to accomodate partial online learning, making this agent a hybrid of both
# Collects a fixed offline dataset (10000 capacity)
# Pretrains the DQN Agent using the offline dataset
# Continue learning through online environment interaction
# Evaluates the final trained policy
# Environmental change is introduced after 60 episodes

# The DQN agent is first pre-trained on the offline dataset to bootstrap initial Q-values, the offline transitions are seeded into the online buffer, and the agent continues learning through online interaction while facing an environmental shift at episode 60
# Basically, checks if an offline-intialized agent can overcome the offline limitation seen in PoC 2 by adapting its policy when physical parameters change online
# Goal of PoC3 is to use online learning to help agent perform better in adaptibility, to see if additional training can make the agent more adaptable to dynamic environmental shifts
# Limitation depends on how well agent performs, and execution runtime of dataset collection

def run_poc3_hybrid(env_name="CartPole-v1", dataset_size=10000, offline_training_steps=3000, online_episodes=120, evaluation_episodes=10):
    # Reset random seeds for reprodicibility
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    
    # Collecting the fixed offline dataset
    print ("\nCollecting Offline Dataset...")
    
    collection_env = gym.make(env_name)
    collection_env.action_space.seed(SEED)
    
    offline_buffer = collect_offline_dataset(collection_env, target_transitions = dataset_size)
    
    collection_env.close()
    
    # Initialise and pretrain DQN Agent
    dimension_env = gym.make(env_name)

    observation_space = cast(Box, dimension_env.observation_space)

    # Error Handling
    if observation_space.shape is None:
        raise ValueError("Expected a fixed-shape observation space.")

    state_dim = observation_space.shape[0]
    action_dim = cast(Discrete, dimension_env.action_space).n

    dimension_env.close()

    agent = DQNAgent(state_dim, action_dim)

    
    print("\n Offline Pretraining...")
    
    agent = train_offline_agent(agent, offline_buffer, training_steps=offline_training_steps)
    
    # Continue Online learning 
    print("\nOnline Fine-Tuning...")
    
    base_env = gym.make(env_name)
    env: NonStationaryEnvironment = NonStationaryEnvironment(base_env)
    env.action_space.seed(SEED)
    
    # Create Online replay buffer
    online_buffer = ReplayBuffer(capacity=20000)
    
    # Transfer offline experiences into online buffer
    online_buffer.buffer.extend(offline_buffer.buffer)
    
    epsilon = 0.2
    eps_decay = 0.98
    min_eps = 0.05
    
    online_rewards = []
    
    
    for ep in range(online_episodes):

        # Introduce environmental change at episode 60
        if ep == 60:
            env.trigger_shift(masspole_factor=3.5, gravity_factor=1.5)

        if ep == 0:
            obs, _ = env.reset(seed=SEED)
        else:
            obs, _ = env.reset()

        ep_reward = 0.0
        done = False

        while not done:
            # Select action using the pretrained policy
            action = agent.select_action(obs, epsilon)

            # Interact with the environment
            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            # Store new experience gained
            online_buffer.push(obs, action, reward, next_obs, done)

            # Update the policy using the combined replay buffer
            agent.update_policy(online_buffer)

            # Move to the next state
            obs = next_obs
            ep_reward += float(reward)

        # Decay exploration
        epsilon = max(min_eps, epsilon * eps_decay)

        # Periodically synchronise target network
        if (ep + 1) % 5 == 0:
            agent.sync_target()

        online_rewards.append(ep_reward)

        # Display progress
        if (ep + 1) % 10 == 0:
            print(
                f"Episode {ep + 1}/{online_episodes} | "
                f"Reward: {ep_reward:.2f} | "
                f"Average Reward (last 10): "
                f"{np.mean(online_rewards[-10:]):.2f} | "
                f"Total Policy Updates: {agent.total_policy_updates}"
            )


    env.close()
    
    # Evaluate final agent state
    print("\n Evaluating Final Hybrid Agent...")
    
    stable_rewards, stable_average = evaluate_agent(
        agent, env_name=env_name, episodes=evaluation_episodes, shifted=False
    )
    
    shifted_rewards, shifted_average = evaluate_agent(
        agent, env_name=env_name, episodes=evaluation_episodes, shifted=True
    )
    
    print("\nPoC 3 Results")
    print(f"Offline Dataset Transitions: {len(offline_buffer)}")
    print(f"Online Episodes: {online_episodes}")
    print(f"Total Policy Updates: {agent.total_policy_updates}")
    print(f"Stable Average Reward: {stable_average:.2f}")
    print(f"Shifted Average Reward: {shifted_average:.2f}")

    return {
        "agent": agent,
        "online_rewards": online_rewards,
        "stable_rewards": stable_rewards,
        "shifted_rewards": shifted_rewards,
        "policy_updates": agent.total_policy_updates,
        "stable_average": stable_average,
        "shifted_average": shifted_average
    }
    
#------------------------------------------------------------------------------------
# Execution of all current PoCs (1-3)
# Summary of all results across all PoCs
# Validate change-aware policy updates to reduce computation while boosting adaptation capabilities

REPETITION_NOTE = (
    "Repeated executions under the existing RNG behavior, "
    "not independently controlled research trials."
)

POC_SETTINGS = {
    1: {"env_name": "CartPole-v1", "episodes": 120},
    2: {
        "env_name": "CartPole-v1", "dataset_size": 10000,
        "training_steps": 3000, "evaluation_episodes": 10,
    },
    3: {
        "env_name": "CartPole-v1", "dataset_size": 10000,
        "offline_training_steps": 3000, "online_episodes": 120,
        "evaluation_episodes": 10,
    },
}

POC_APPROACHES = {
    1: ("fixed_frequency", "change_aware"),
    2: ("offline",),
    3: ("hybrid",),
}


def parse_experiment_args(argv=None):
    parser = argparse.ArgumentParser(description="Run the CartPole proof-of-concept experiments.")
    parser.add_argument("--poc", type=int, choices=POC_SETTINGS, help="Run just this PoC.")
    parser.add_argument(
        "--runs", type=int, default=1,
        help="Repeated executions per selected PoC (default: 1). " + REPETITION_NOTE,
    )
    args = parser.parse_args(argv)
    if args.runs < 1:
        parser.error("--runs must be a positive integer")
    return args


def publish_result_file(path, contents):
    temporary_path = None
    try:
        # Stage the complete text beside the destination so both paths are on
        # the same filesystem. Close the temporary file before publishing it.
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as output:
            temporary_path = Path(output.name)
            output.write(contents)

        # A hard link publishes the completed file in one operation. It raises
        # FileExistsError if the destination already exists, even if another
        # process created that destination while we were writing.
        os.link(temporary_path, path)
    finally:
        if temporary_path is not None:
            try:
                # After publication, removing this name leaves the final file intact.
                temporary_path.unlink(missing_ok=True)
            except OSError as error:
                print(f"Temporary file cleanup failed: {error}", file=sys.stderr)


def write_run_log(batch_dir, record):
    filename = f"run_{record['run_index']:03d}"
    if record["poc"] == 1:
        filename += f"_{record['approach']}"
    path = batch_dir / f"{filename}.json"
    # This saved status is visible only if publication succeeds.
    saved_record = {**record, "export_status": "saved"}
    contents = json.dumps(saved_record, indent=2, allow_nan=False) + "\n"
    publish_result_file(path, contents)


def run_poc_trial(poc, settings, run_index, batch_dir, metadata, records):
    for approach in POC_APPROACHES[poc]:
        config = settings.copy()
        if poc == 1:
            # Both online arms share a run index and differ only in this runner argument.
            config["change_aware"] = approach == "change_aware"
        record = {
            **metadata,
            "poc": poc,
            "run_index": run_index,
            "approach": approach,
            "configuration": config,
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        interruption = None
        try:
            print(f"\nPoC {poc} | Run {run_index} | {approach.replace('_', ' ')}")
            if poc == 1:
                # PoC 1: Pure Online Learning
                # Fixed-frequency control group and change-aware policy update group.
                rewards, updates = run_poc1_pure_online(**config)
                metrics = {
                    "training_rewards": [float(reward) for reward in rewards],
                    "last_10_training_average": float(np.mean(rewards[-10:])),
                    "policy_updates": int(updates),
                }
            else:
                if poc == 2:
                    # PoC 2: Pure Offline Learning
                    runner = run_poc2_pure_offline
                else:
                    # PoC 3: Hybrid Offline-Online Learning
                    runner = run_poc3_hybrid
                result = runner(**config)
                metrics = {
                    "stable_rewards": [float(reward) for reward in result["stable_rewards"]],
                    "shifted_rewards": [float(reward) for reward in result["shifted_rewards"]],
                    "stable_average": float(result["stable_average"]),
                    "shifted_average": float(result["shifted_average"]),
                    "policy_updates": int(result["policy_updates"]),
                }
                if poc == 3:
                    metrics["training_rewards"] = [float(reward) for reward in result["online_rewards"]]

            # Treat invalid numerical results as failed runs before opening the log file.
            json.dumps(metrics, allow_nan=False)
            record.update(status="completed", metrics=metrics)
        except KeyboardInterrupt as error:
            interruption = error
            record.update(status="interrupted", error={"type": "KeyboardInterrupt", "message": "Ctrl+C"})
        except Exception as error:
            record.update(
                status="failed",
                error={"type": type(error).__name__, "message": str(error)},
            )
            print(f"Run failed ({type(error).__name__}): {error}", file=sys.stderr)

        record["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        record["export_status"] = "interrupted"
        records.append(record)
        # The computational outcome and the export outcome are independent.
        # Keep failed exports in memory so the batch summary can report them.
        try:
            write_run_log(batch_dir, record)
            record["export_status"] = "saved"
        except KeyboardInterrupt:
            record["export_status"] = "interrupted"
            print(f"JSON export interrupted for run {run_index} ({approach}).", file=sys.stderr)
            raise
        except OSError as error:
            record["export_status"] = "failed"
            print(f"JSON export failed for run {run_index} ({approach}): {error}", file=sys.stderr)
        if interruption is not None:
            raise interruption


def write_batch_summary(batch_dir, records, poc, metadata):
    metric_names = ("policy_updates", "last_10_training_average", "stable_average", "shifted_average")
    # A result is usable only if computation finished and its JSON was published.
    saved_results = [
        record for record in records
        if record["status"] == "completed" and record["export_status"] == "saved"
    ]
    complete_pairs = []
    incomplete_pairs = []
    if poc == 1:
        for run_index in sorted({record["run_index"] for record in records}):
            completed_arms = {
                record["approach"] for record in saved_results
                if record["run_index"] == run_index
            }
            if completed_arms == set(POC_APPROACHES[1]):
                complete_pairs.append(run_index)
            else:
                incomplete_pairs.append(run_index)

    rows = []
    for approach in POC_APPROACHES[poc]:
        attempts = [record for record in records if record["approach"] == approach]
        usable = [record for record in saved_results if record["approach"] == approach]
        unsaved = [record for record in attempts if record["export_status"] != "saved"]
        row = {
            "batch_id": metadata["batch_id"],
            "poc": poc,
            "approach": approach,
            "planned_runs": metadata["requested_runs"],
            "attempted": len(attempts),
            "completed": sum(record["status"] == "completed" for record in attempts),
            "saved_json": sum(record["export_status"] == "saved" for record in attempts),
            "export_failed": sum(record["export_status"] == "failed" for record in attempts),
            "export_interrupted": sum(record["export_status"] == "interrupted" for record in attempts),
            "unsaved_run_indices": " ".join(str(record["run_index"]) for record in unsaved),
            "aggregate_runs": len(usable),
            "statistics_scope": "per approach, saved completed runs",
            "failed": sum(record["status"] == "failed" for record in attempts),
            "interrupted": sum(record["status"] == "interrupted" for record in attempts),
            "complete_pair_indices": " ".join(map(str, complete_pairs)),
            "incomplete_pair_indices": " ".join(map(str, incomplete_pairs)),
            "repetition_note": REPETITION_NOTE,
        }
        for metric in metric_names:
            values = [record["metrics"][metric] for record in usable if metric in record["metrics"]]
            row[f"{metric}_mean"] = mean(values) if values else None
            row[f"{metric}_std"] = stdev(values) if len(values) > 1 else None
        rows.append(row)

    # Format the CSV before publication, using the same no-overwrite path as JSON.
    with StringIO(newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        publish_result_file(batch_dir / "summary.csv", output.getvalue())

    for row in rows:
        print(
            f"PoC {poc} | {row['approach'].replace('_', ' ')} | "
            f"{row['completed']}/{row['planned_runs']} completed, "
            f"{row['failed']} failed, {row['interrupted']} interrupted"
        )
        print(
            f"  JSON: {row['saved_json']} saved, {row['export_failed']} failed, "
            f"{row['export_interrupted']} interrupted. "
            f"Per-approach statistics use {row['aggregate_runs']} saved completed runs."
        )
        for metric in metric_names:
            average = row[f"{metric}_mean"]
            deviation = row[f"{metric}_std"]
            if average is not None:
                spread = f" (sample SD {deviation:.2f})" if deviation is not None else ""
                print(f"  {metric.replace('_', ' ')}: {average:.2f}{spread}")
    if poc == 1:
        # Pair status is descriptive. The rows above summarize each approach separately.
        print(f"  Pair status: {len(complete_pairs)} complete, {len(incomplete_pairs)} incomplete")
    print(f"  Results: {batch_dir}")


def main(argv=None):
    args = parse_experiment_args(argv)

    # Selection of PoCs to test and experiment with
    RUN_POC1 = True
    RUN_POC2 = True
    RUN_POC3 = True
    default_selection = {1: RUN_POC1, 2: RUN_POC2, 3: RUN_POC3}
    selected = [args.poc] if args.poc is not None else [
        poc for poc, enabled in default_selection.items() if enabled
    ]

    project_dir = Path(__file__).resolve().parent
    started_at = datetime.now(timezone.utc)
    batch_id = f"{started_at:%Y%m%dT%H%M%S%fZ}-{uuid4().hex[:12]}"
    git = {"commit": None, "working_tree_status": None}
    for field, command in (
        ("commit", ["rev-parse", "HEAD"]),
        ("working_tree_status", ["status", "--porcelain"]),
    ):
        try:
            result = subprocess.run(
                ["git", *command], cwd=project_dir, capture_output=True, text=True,
                check=True, timeout=5,
            )
            git[field] = result.stdout.strip()
        except (OSError, subprocess.SubprocessError, UnicodeError):
            # Git metadata is optional. An empty status from Git means clean.
            pass

    metadata = {
        "batch_id": batch_id,
        "batch_started_at_utc": started_at.isoformat(),
        "requested_runs": args.runs,
        "repetition_note": REPETITION_NOTE,
        "existing_seed_setting": SEED,
        "device": str(device),
        "software_versions": {
            "python": sys.version.split()[0],
            "pytorch": str(torch.__version__),
            "gymnasium": gym.__version__,
            "numpy": np.__version__,
        },
        "git": git,
    }
    print(REPETITION_NOTE)

    # Store experiment results for later comparison
    batches = {}
    exit_code = 0
    try:
        for poc in selected:
            batch_dir = project_dir / "results" / "cartpole" / f"poc{poc}" / batch_id
            batch_dir.mkdir(parents=True, exist_ok=False)
            records = []
            batches[poc] = (batch_dir, records)
            for run_index in range(1, args.runs + 1):
                run_poc_trial(poc, POC_SETTINGS[poc], run_index, batch_dir, metadata, records)
            if any(
                record["status"] != "completed" or record["export_status"] != "saved"
                for record in records
            ):
                exit_code = 1
    except KeyboardInterrupt:
        print("\nExecution interrupted. Writing summaries for started PoCs.", file=sys.stderr)
        exit_code = 130
    except OSError as error:
        print(f"Result export failed: {error}", file=sys.stderr)
        exit_code = 1

    # Final Experiment Comparison
    print("\nExperiment summary")
    for poc, (batch_dir, records) in batches.items():
        try:
            write_batch_summary(batch_dir, records, poc, metadata)
        except OSError as error:
            print(f"Summary export failed: {error}", file=sys.stderr)
            if exit_code != 130:
                exit_code = 1
        except KeyboardInterrupt:
            print("\nSummary export interrupted.", file=sys.stderr)
            return 130
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
