# Import Libraries
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import argparse
import csv
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys

from collections import deque
from typing import cast
from gymnasium.envs.classic_control.cartpole import CartPoleEnv
from gymnasium.spaces import Discrete, Box
from copy import deepcopy
from datetime import datetime, timezone
from io import BytesIO, StringIO
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter
from tempfile import NamedTemporaryFile
from uuid import uuid4
from zipfile import BadZipFile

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

# Experimental protocol settings.
PROTOCOL_VERSION = "cartpole-phase2-v1"
DQN_SEED = 42
PREDICTOR_SEED = 43
DATASET_SEED = 1000
DATASET_FORMAT = 1
EVALUATION_FIRST_SEED = 2001
DATASET_DIR = Path(__file__).resolve().parent / "datasets" / "cartpole"


def derive_seed(training_seed, namespace, stream):
    # Explicit labels keep seed assignments independent of execution order.
    label = f"{PROTOCOL_VERSION}|{training_seed}|{namespace}|{stream}"
    return int.from_bytes(hashlib.sha256(label.encode()).digest(), "big")


def prepare_attempt(poc, run_index, evidence, *, evaluation_episodes=0, change_aware=False):
    if type(run_index) is not int or run_index < 1:
        raise ValueError("run_index must be a positive integer")
    training_seed = 100 + run_index
    seeds = {}
    if poc in (1, 3):
        for stream in ("environment", "exploration", "online_replay"):
            seeds[stream] = derive_seed(training_seed, f"poc{poc}", stream)
    if poc in (2, 3):
        seeds["offline_replay"] = derive_seed(training_seed, "offline-pretraining", "replay")
    if change_aware:
        seeds["scheduler"] = derive_seed(training_seed, "poc1", "scheduler")
    evidence.update(
        training_seed=training_seed,
        rng_seeds=seeds,
        evaluation_seeds=list(range(EVALUATION_FIRST_SEED, EVALUATION_FIRST_SEED + evaluation_episodes)),
        stochastic_torch_training=False,
        models={},
    )
    return seeds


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
    def __init__(self, capacity, rng=None):
        self.rng = rng if rng is not None else random.Random()
        self.buffer = deque(maxlen=capacity)
    
    # Append tuple into the buffer
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state,action, reward, next_state, done))
    
    # Sample a mini-batch uniformly at random for gradient-based training
    def sample(self, batch_size):
        batch = self.rng.sample(self.buffer, batch_size)              # Select random elements from deque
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

# Reference models are private CPU templates. Every attempt receives a deep copy.
INITIAL_MODELS = {}


def fingerprint_arrays(arrays):
    """Hash named arrays in order-independent, little-endian form."""
    digest = hashlib.sha256(b"named-arrays-v1")
    for name in sorted(arrays):
        array = np.asarray(arrays[name])
        array = np.ascontiguousarray(array.astype(array.dtype.newbyteorder("<"), copy=False))
        # Hash the original shape, including scalar shapes, before writing values.
        header = json.dumps([name, list(np.shape(arrays[name])), array.dtype.str]).encode()
        digest.update(len(header).to_bytes(8, "big"))
        digest.update(header)
        digest.update(array.tobytes())
    return digest.hexdigest()


def model_fingerprint(model):
    return fingerprint_arrays({
        name: value.detach().cpu().numpy() for name, value in model.state_dict().items()
    })


def initial_model(model_type, state_dim, action_dim, seed):
    key = (model_type, state_dim, action_dim, seed)
    if key not in INITIAL_MODELS:
        # Linear layers initialise on CPU. Restore the CPU stream on exit and
        # avoid torch.manual_seed(), which would also reset accelerator streams.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            reference = model_type(state_dim, action_dim)
        INITIAL_MODELS[key] = (reference, model_fingerprint(reference))
    reference, expected = INITIAL_MODELS[key]
    return deepcopy(reference).to(device), expected


def verify_initial_model(evidence, name, model, expected, seed, optimizer=None):
    observed = model_fingerprint(model)
    fresh = None if optimizer is None else not optimizer.state
    evidence[name] = {
        "initialisation_seed": seed,
        "reference_sha256": expected,
        "initial_sha256": observed,
        "optimizer_fresh": fresh,
        "status": "PASSED" if observed == expected and fresh is not False else "FAILED",
    }
    if observed != expected or fresh is False:
        raise ValueError(f"{name} failed initial parameters or optimizer verification")


def offline_checkpoint(agent):
    # Adam's state is keyed by parameter index in its state dictionary. Digest
    # each tensor so the JSON need not contain the full optimizer checkpoint.
    optimizer = agent.optimizer.state_dict()
    tensors = {
        f"{index}.{name}": value.detach().cpu().numpy()
        for index, state in optimizer["state"].items()
        for name, value in state.items()
    }
    return {
        "policy_sha256": model_fingerprint(agent.q_net),
        "target_sha256": model_fingerprint(agent.target_net),
        "optimizer_state_sha256": fingerprint_arrays(tensors),
        # Normalize tuples (such as Adam betas) to the same form in memory and JSON.
        "optimizer_groups": json.loads(json.dumps(optimizer["param_groups"], allow_nan=False)),
        "executed_updates": agent.total_policy_updates,
    }


# Complete DQN Agent handling action selection, Q-value estimation, and target network synchronization
class DQNAgent:
    # Initialise everything required
    def __init__(self, state_dim, action_dim, gamma=0.99, lr=1e-3, *, exploration_rng=None, evidence=None):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma

        self.exploration_rng = exploration_rng if exploration_rng is not None else random.Random()
        self.q_net, reference = initial_model(QNetwork, state_dim, action_dim, DQN_SEED)
        # The target starts at the same weights without another random construction.
        self.target_net = deepcopy(self.q_net)

        # Adam optimizer managing gradient updates for behavior network weights
        self.optimizer = optim.Adam(self.q_net.parameters(), lr=lr)
        # tracks the total number of gradient descent policy updates performed
        self.total_policy_updates = 0

        models = {} if evidence is None else evidence
        verify_initial_model(models, "policy", self.q_net, reference, DQN_SEED, self.optimizer)
        verify_initial_model(models, "target", self.target_net, reference, DQN_SEED)

    # Epsilon-greedy action selection
    # Exploration for agent
    def select_action(self, state, epsilon = 0.05):
        # pick an action completely at random with probability epsilon
        if epsilon > 0 and self.exploration_rng.random() < epsilon:
            return self.exploration_rng.randint(0, self.action_dim - 1)
        
        # Choose greedy action with highest predicted Q-value
        with torch.no_grad():
            s = torch.FloatTensor(state).unsqueeze(0).to(device)
            q_values = self.q_net(s)
            return torch.argmax(q_values, dim=1).item()
    
    def update_policy(self, buffer, batch_size = 64, *, execution=None):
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
        if execution is not None:
            execution.check()
        self.optimizer.step()           # Update behavior network weights using Adam optimizer
        
        self.total_policy_updates += 1
        if execution is not None:
            execution.optimizer_step("dqn")
        return loss.item()
    
    # Hard copy behavior network parameters into target network
    def sync_target(self):
        self.target_net.load_state_dict(self.q_net.state_dict())
    
# Offline Data Collection
# Collects transitions using a purely exploratory (random) policy to form a static offline dataset.
def collect_offline_dataset(env, target_transitions=10000, *, reset_seed=DATASET_SEED, execution=None):
    print(f"\nCollecting {target_transitions} offline transistions...")     # Notice for collection of offline transitions
    buffer = ReplayBuffer(capacity = target_transitions + 1000)
    # Reset environment to get starting state observation
    obs, _ = env.reset(seed=reset_seed)
    
    # Loop until the specified number of transitions has been collected
    for _ in range(target_transitions):
        if execution is not None:
            execution.check()
        # Random Exploration policy
        action = env.action_space.sample()                              # Sample a random uniform action from the action space
        next_obs, reward, terminated, truncated, _ = env.step(action)   # Execute action in environment to receive step transition
        done = terminated or truncated                                  # Store transition tuple into the offline buffer
        buffer.push(obs, action, reward, next_obs, done)                # If episode ends, reset environment; otherwise, progress to next observation
        if execution is not None:
            execution.transition(reward, done)
        if done:
            obs, _ = env.reset()
        else:
            obs = next_obs
    
    print("Offline dataset collected successfully.")
    return buffer                                           # Return populated offline buffer

def dataset_recipe(env_name, transition_count):
    return {
        "format_version": DATASET_FORMAT,
        "protocol_version": PROTOCOL_VERSION,
        "environment": env_name,
        "gymnasium": gym.__version__,
        "numpy": np.__version__,
        "transition_count": transition_count,
        "collection_policy": "uniform_random_nominal",
        "collection_seed": DATASET_SEED,
        "reset_seed": derive_seed(DATASET_SEED, "dataset", "environment"),
        "action_seed": derive_seed(DATASET_SEED, "dataset", "action_space"),
    }


def dataset_content_sha256(recipe, arrays):
    text = json.dumps(recipe, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(f"{text}|{fingerprint_arrays(arrays)}".encode()).hexdigest()


def read_offline_dataset(data, recipe, state_dim, action_dim):
    count = recipe["transition_count"]
    schema = {
        "states": ((count, state_dim), np.dtype("<f4")),
        "actions": ((count,), np.dtype("<i8")),
        "rewards": ((count,), np.dtype("<f8")),
        "next_states": ((count, state_dim), np.dtype("<f4")),
        "dones": ((count,), np.dtype("?")),
    }
    with np.load(BytesIO(data), allow_pickle=False) as archive:
        if set(archive.files) != {*schema, "metadata"} or len(archive.files) != len(schema) + 1:
            raise ValueError("Unexpected offline dataset fields")
        metadata = json.loads(archive["metadata"].item())
        arrays = {name: archive[name] for name in schema}
    if metadata.get("recipe") != recipe:
        raise ValueError("Offline dataset recipe mismatch")
    for name, (shape, dtype) in schema.items():
        values = arrays[name]
        if values.shape != shape or values.dtype != dtype or not np.isfinite(values).all():
            raise ValueError(f"Invalid offline dataset field: {name}")
        values.setflags(write=False)
    if np.any(arrays["actions"] < 0) or np.any(arrays["actions"] >= action_dim):
        raise ValueError("Offline dataset contains an invalid action")
    checksum = dataset_content_sha256(recipe, arrays)
    if metadata.get("content_sha256") != checksum:
        raise ValueError("Offline dataset content checksum mismatch")
    return arrays, checksum


def load_offline_replay(env_name, count, replay_seed, evidence, *, execution=None):
    execution = execution or AttemptExecution()
    execution.start_phase("dataset_load")
    recipe = dataset_recipe(env_name, count)
    recipe_id = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
    path = DATASET_DIR / f"random-{recipe_id}.npz"
    provenance = {"recipe": recipe, "path": str(path), "disposition": "UNVERIFIED",
                  "collection_seconds": None}
    evidence["dataset"] = provenance
    env = gym.make(env_name)
    try:
        state_dim = int(env.observation_space.shape[0])
        action_dim = int(cast(Discrete, env.action_space).n)
        if not path.exists():
            execution.start_phase("dataset_collection")
            started = perf_counter()
            try:
                env.action_space.seed(recipe["action_seed"])
                collected = collect_offline_dataset(
                    env, count, reset_seed=recipe["reset_seed"], execution=execution
                )
            finally:
                provenance["collection_seconds"] = perf_counter() - started
            states, actions, rewards, next_states, dones = zip(*collected.buffer)
            arrays = {
                "states": np.asarray(states, dtype="<f4"),
                "actions": np.asarray(actions, dtype="<i8"),
                "rewards": np.asarray(rewards, dtype="<f8"),
                "next_states": np.asarray(next_states, dtype="<f4"),
                "dones": np.asarray(dones, dtype="?"),
            }
            metadata = {"recipe": recipe, "content_sha256": dataset_content_sha256(recipe, arrays)}
            payload = BytesIO()
            np.savez(payload, metadata=json.dumps(metadata), **arrays)
            data = payload.getvalue()
            read_offline_dataset(data, recipe, state_dim, action_dim)
            DATASET_DIR.mkdir(parents=True, exist_ok=True)
            execution.check()
            try:
                publish_result_file(path, data)
                provenance["disposition"] = "generated"
            except FileExistsError:
                # A simultaneous collector may publish first. Validate its file below.
                provenance["disposition"] = "reused"
        else:
            provenance["disposition"] = "reused"
    finally:
        env.close()

    execution.start_phase("dataset_load")
    data = path.read_bytes()
    provenance["file_sha256"] = hashlib.sha256(data).hexdigest()
    arrays, checksum = read_offline_dataset(data, recipe, state_dim, action_dim)
    provenance.update(content_sha256=checksum, state_dim=state_dim, action_dim=action_dim)
    # Each attempt gets private mutable transitions, never a view into the source.
    replay = ReplayBuffer(capacity=count + 1000, rng=random.Random(replay_seed))
    for s, a, r, next_s, done in zip(*(arrays[name] for name in (
        "states", "actions", "rewards", "next_states", "dones"
    ))):
        replay.push(s.copy(), int(a), float(r), next_s.copy(), bool(done))
        execution.check()
    return replay, state_dim, action_dim


# Train a DQN agent using previously collected dataset.
# The agent does not interact with the environment here, it only samples existing transitions from the repla buffer
def train_offline_agent(agent, offline_buffer, training_steps=3000, *, execution=None):
    execution = execution or AttemptExecution()
    execution.start_phase("offline_training")
    print("\nStarting offline policy training...")
    
    # Run offline optimization loop for a fixed number of gradient update steps
    for step in range(training_steps):
        # Sample a batch and update the policy
        agent.update_policy(offline_buffer, execution=execution)
        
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
def evaluate_agent(agent, env_name="CartPole-v1", episodes=10, shifted=False, *, seeds=None,
                   execution=None):
    execution = execution or AttemptExecution()
    execution.start_phase("shifted_evaluation" if shifted else "nominal_evaluation")
    base_env = gym.make(env_name)
    env = NonStationaryEnvironment(base_env)
    
    try:
        # Apply environmental change when testing shifted dynamics
        if shifted:
            env.trigger_shift(masspole_factor=3.5, gravity_factor=1.5)
        
        # List to track cumulative rewards for each evaluation episode
        evaluation_rewards = []
    
        # Reuse the same independent evaluation resets in both physics conditions.
        if seeds is None:
            seeds = range(EVALUATION_FIRST_SEED, EVALUATION_FIRST_SEED + episodes)
        for seed in seeds:
            obs, _ = env.reset(seed=seed)
            done = False
            ep_reward = 0.0
        
            # Run episode until termination
            while not done:
                execution.check()
                # Epsilon = 0 means the agent uses its learned policy
                action = agent.select_action(obs, epsilon=0.0)
                next_obs, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
            
                # Transition to next observation and accumulate reward
                obs = next_obs
                ep_reward += float(reward)
                execution.transition(reward, done)
            
            # Store total episode reward
            evaluation_rewards.append(ep_reward)

    finally:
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

def run_poc1_pure_online(env_name="CartPole-v1", episodes=120, change_aware=False,
                         *, run_index=1, evidence=None, execution=None):
    execution = execution or AttemptExecution()
    evidence = {} if evidence is None else evidence
    seeds = prepare_attempt(1, run_index, evidence, change_aware=change_aware)

    base_env = gym.make(env_name)
    env: NonStationaryEnvironment = NonStationaryEnvironment(base_env)

    try:
        observation_space = cast(Box, env.observation_space)

        # Guard clause against malformed observation spaces
        if observation_space.shape is None:
            raise ValueError("Expected a fixed-shape observation space.")

        state_dim = observation_space.shape[0]
        action_dim = cast(Discrete, env.action_space).n

        # Initialize online DQN agent
        execution.start_phase("setup")
        agent = DQNAgent(state_dim, action_dim, exploration_rng=random.Random(seeds["exploration"]),
                         evidence=evidence["models"])
        online_buffer = ReplayBuffer(capacity=20000, rng=random.Random(seeds["online_replay"]))
        # Store experiences gathered in online replay buffer.

        # Only use the dynamics predictor for the change-aware approach
        # Dynamics Predictor Model to Track Environmental Changes
        if change_aware:
            dynamics_predictor, reference = initial_model(
                DynamicsPredictor, state_dim, action_dim, PREDICTOR_SEED
            )
            dyn_optimizer = optim.Adam(dynamics_predictor.parameters(), lr=1e-3)
            verify_initial_model(evidence["models"], "predictor", dynamics_predictor,
                                 reference, PREDICTOR_SEED, dyn_optimizer)
            scheduler_rng = random.Random(seeds["scheduler"])

        # Epsilon-greedy exploration parameters
        epsilon = 1.0       # Start with 100% random exploration
        eps_decay = 0.98    # Multiplicative decay rate per episode
        min_eps = 0.05      # Exploration floor (minimum 5% exploration)

        # Log list of cumulative rewards across episodes
        rewards_history = []
        evidence["partial_training_rewards"] = rewards_history

        error_threshold = 0.08      # Threshold for residual prediction error to classify an environmental change
        detector_warmup_steps = 500 # Number of initial steps
        total_steps = 0             # Global environment interaction step counter

        # Main online training loop across episodes
        execution.start_phase("online_training")
        for ep in range(episodes):

            # Trigger non-stationary shift at episode 60
            if ep == 60:
                env.trigger_shift(masspole_factor=3.5, gravity_factor=1.5)

            # Seed the first episode to enforce identical start across runs
            if ep == 0:
                obs, _ = env.reset(seed=seeds["environment"])
            else:
                obs, _ = env.reset()

            ep_reward = 0.0
            done = False

            # Step-level interaction loop within an episode
            while not done:
                execution.check()
                # Select action via epsilon-greedy strategy
                action = agent.select_action(obs, epsilon)

                # Step the environment with chosen action
                next_obs, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                execution.transition(reward, done)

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
                    execution.check()
                    dyn_optimizer.step()
                    execution.optimizer_step("predictor")

                    # Give the predictor time to learn normal dynamics
                    if total_steps <= detector_warmup_steps:

                        # Continue normal policy learning during warmup
                        agent.update_policy(online_buffer, execution=execution)

                    # Adjust policy updates according to prediction error
                    elif pred_error > error_threshold:

                        for _ in range(2):
                            agent.update_policy(online_buffer, execution=execution)
                
                    # Low prediction error throttles updates to 25% frequency (saves 75% computational updates)
                    elif scheduler_rng.random() < 0.25:

                        agent.update_policy(online_buffer, execution=execution)

                else:

                    # Control group: update policy every step
                    agent.update_policy(online_buffer, execution=execution)

                # Advance state and accumulate reward
                obs = next_obs
                ep_reward += float(reward)

            # Epsilon decay
            epsilon = max(min_eps, epsilon * eps_decay)

            # Synchronize target network every 5 episodes
            if ep % 5 == 0:
                agent.sync_target()

            rewards_history.append(ep_reward)

    finally:
        env.close()
    print(
        f"\nPoC 1 Completed."
        f"\nApproach: {'Change-aware' if change_aware else 'Fixed-frequency'}"
        f"\nTotal Policy Updates: {agent.total_policy_updates}"
        f"\nFinal Average Reward: {np.mean(rewards_history[-10:]):.2f}"
    )


    # Return logged episode rewards and total policy updates executed
    evidence.pop("partial_training_rewards")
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

def run_poc2_pure_offline(env_name="CartPole-v1", dataset_size=10000, training_steps=3000,
                          evaluation_episodes=10, *, run_index=1, evidence=None, execution=None):
    execution = execution or AttemptExecution()
    evidence = {} if evidence is None else evidence
    seeds = prepare_attempt(2, run_index, evidence, evaluation_episodes=evaluation_episodes)
    # Load the shared offline dataset into a private working replay buffer.
    offline_buffer, state_dim, action_dim = load_offline_replay(
        env_name, dataset_size, seeds["offline_replay"], evidence, execution=execution
    )

    # Initialize DQN Agent
    execution.start_phase("setup")
    agent = DQNAgent(state_dim, action_dim, evidence=evidence["models"])

    # Train exclusively on the offline dataset
    agent = train_offline_agent(agent, offline_buffer, training_steps=training_steps, execution=execution)
    evidence["offline_checkpoint"] = offline_checkpoint(agent)
    
    # Evaluate the trained agent under Original environment dynamics
    stable_rewards, stable_average = evaluate_agent(agent, env_name=env_name, episodes=evaluation_episodes, shifted=False, seeds=evidence["evaluation_seeds"], execution=execution)
    
    # Evaluate under changed/shifted environment dynamics
    shifted_rewards, shifted_average = evaluate_agent(agent, env_name=env_name, episodes=evaluation_episodes, shifted=True, seeds=evidence["evaluation_seeds"], execution=execution)
    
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

def run_poc3_hybrid(env_name="CartPole-v1", dataset_size=10000, offline_training_steps=3000,
                    online_episodes=120, evaluation_episodes=10, *, run_index=1, evidence=None, execution=None):
    execution = execution or AttemptExecution()
    evidence = {} if evidence is None else evidence
    seeds = prepare_attempt(3, run_index, evidence, evaluation_episodes=evaluation_episodes)
    # Start from the same source data, weights and replay stream as PoC 2.
    offline_buffer, state_dim, action_dim = load_offline_replay(
        env_name, dataset_size, seeds["offline_replay"], evidence, execution=execution
    )
    execution.start_phase("setup")
    agent = DQNAgent(state_dim, action_dim, exploration_rng=random.Random(seeds["exploration"]),
                     evidence=evidence["models"])

    print("\n Offline Pretraining...")
    
    agent = train_offline_agent(agent, offline_buffer, training_steps=offline_training_steps, execution=execution)
    evidence["offline_checkpoint"] = offline_checkpoint(agent)
    
    # Continue Online learning 
    print("\nOnline Fine-Tuning...")
    
    base_env = gym.make(env_name)
    env: NonStationaryEnvironment = NonStationaryEnvironment(base_env)
    
    try:
        # Create Online replay buffer
        online_buffer = ReplayBuffer(capacity=20000, rng=random.Random(seeds["online_replay"]))
    
        # Transfer offline experiences into online buffer
        online_buffer.buffer.extend(offline_buffer.buffer)
    
        epsilon = 0.2
        eps_decay = 0.98
        min_eps = 0.05
    
        online_rewards = []
        evidence["partial_training_rewards"] = online_rewards
    
    
        execution.start_phase("online_training")
        for ep in range(online_episodes):

            # Introduce environmental change at episode 60
            if ep == 60:
                env.trigger_shift(masspole_factor=3.5, gravity_factor=1.5)

            if ep == 0:
                obs, _ = env.reset(seed=seeds["environment"])
            else:
                obs, _ = env.reset()

            ep_reward = 0.0
            done = False

            while not done:
                execution.check()
                # Select action using the pretrained policy
                action = agent.select_action(obs, epsilon)

                # Interact with the environment
                next_obs, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                execution.transition(reward, done)

                # Store new experience gained
                online_buffer.push(obs, action, reward, next_obs, done)

                # Update the policy using the combined replay buffer
                agent.update_policy(online_buffer, execution=execution)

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


    finally:
        env.close()
    
    # Evaluate final agent state
    print("\n Evaluating Final Hybrid Agent...")
    
    stable_rewards, stable_average = evaluate_agent(
        agent, env_name=env_name, episodes=evaluation_episodes, shifted=False, seeds=evidence["evaluation_seeds"], execution=execution
    )
    
    shifted_rewards, shifted_average = evaluate_agent(
        agent, env_name=env_name, episodes=evaluation_episodes, shifted=True, seeds=evidence["evaluation_seeds"], execution=execution
    )
    
    print("\nPoC 3 Results")
    print(f"Offline Dataset Transitions: {len(offline_buffer)}")
    print(f"Online Episodes: {online_episodes}")
    print(f"Total Policy Updates: {agent.total_policy_updates}")
    print(f"Stable Average Reward: {stable_average:.2f}")
    print(f"Shifted Average Reward: {shifted_average:.2f}")

    evidence.pop("partial_training_rewards")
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

REPETITION_NOTE = "Controlled training seeds with fixed initial model parameters."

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


def execution_environment():
    return {
        "software_versions": {
            "python": sys.version.split()[0],
            "pytorch": str(torch.__version__),
            "gymnasium": gym.__version__,
            "numpy": np.__version__,
        },
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if device.type == "cuda" else None,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "thread_environment": {name: os.environ.get(name) for name in (
            "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "CUBLAS_WORKSPACE_CONFIG"
        )},
    }


def is_sha256(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def validate_completed_run(record):
    """Check individual evidence before publication and when reading saved results."""
    config = record["configuration"]
    evidence = record["reproducibility"]
    poc = record["poc"]
    if record["protocol_version"] != PROTOCOL_VERSION:
        raise ValueError("Unsupported experimental protocol")
    if record["approach"] not in POC_APPROACHES[poc]:
        raise ValueError("Unexpected PoC approach")
    aware = record["approach"] == "change_aware"
    if poc == 1 and config["change_aware"] is not aware:
        raise ValueError("PoC 1 configuration does not match its approach")
    expected = {}
    prepare_attempt(poc, record["run_index"], expected, change_aware=aware,
                    evaluation_episodes=config.get("evaluation_episodes", 0))
    for field in ("training_seed", "rng_seeds", "evaluation_seeds", "stochastic_torch_training"):
        if evidence[field] != expected[field]:
            raise ValueError(f"Unexpected {field}")
    models = evidence["models"]
    expected_models = {"policy", "target", "predictor"} if aware else {"policy", "target"}
    if models.keys() != expected_models:
        raise ValueError("Initial model evidence is incomplete")
    for name, model in models.items():
        seed = PREDICTOR_SEED if name == "predictor" else DQN_SEED
        fresh = None if name == "target" else True
        if (not is_sha256(model["initial_sha256"]) or model["initial_sha256"] != model["reference_sha256"]
                or model["initialisation_seed"] != seed or model["optimizer_fresh"] is not fresh
                or model["status"] != "PASSED"):
            raise ValueError(f"Invalid initialization evidence for {name}")
    if models["policy"]["initial_sha256"] != models["target"]["initial_sha256"]:
        raise ValueError("Target does not match the initial policy")

    metrics = record["metrics"]
    json.dumps(metrics, allow_nan=False)
    if type(metrics["policy_updates"]) is not int or metrics["policy_updates"] < 0:
        raise ValueError("Invalid DQN update count")
    if poc == 1:
        reward_checks = (("training_rewards", "last_10_training_average", config["episodes"]),)
    else:
        reward_checks = (
            ("stable_rewards", "stable_average", config["evaluation_episodes"]),
            ("shifted_rewards", "shifted_average", config["evaluation_episodes"]),
        )
        if poc == 3:
            reward_checks += (("training_rewards", None, config["online_episodes"]),)
    for rewards_key, average_key, length in reward_checks:
        rewards = metrics[rewards_key]
        if (not isinstance(rewards, list) or len(rewards) != length
                or any(type(reward) not in (int, float) or not np.isfinite(reward) for reward in rewards)):
            raise ValueError(f"Invalid recorded episodes for {rewards_key}")
        if average_key is not None:
            samples = rewards[-10:] if poc == 1 else rewards
            average = metrics[average_key]
            if (not samples or type(average) not in (int, float)
                    or not np.isclose(mean(samples), average, rtol=1e-12, atol=1e-12)):
                raise ValueError(f"Inconsistent {average_key}")

    if poc in (2, 3):
        dataset = evidence["dataset"]
        recipe = dataset_recipe(config["env_name"], config["dataset_size"])
        # Historical local records may have been produced by a different version.
        for version in ("gymnasium", "numpy"):
            recipe[version] = record["execution_environment"]["software_versions"][version]
        if (dataset["recipe"] != recipe or dataset["disposition"] not in ("generated", "reused")
                or not all(is_sha256(dataset[key]) for key in ("file_sha256", "content_sha256"))):
            raise ValueError("Invalid dataset provenance")
        checkpoint = evidence["offline_checkpoint"]
        budget = config["training_steps"] if poc == 2 else config["offline_training_steps"]
        if (checkpoint["executed_updates"] != budget or metrics["policy_updates"] < budget
                or (poc == 2 and metrics["policy_updates"] != budget)
                or not checkpoint["optimizer_groups"]
                or not all(is_sha256(checkpoint[key]) for key in (
                    "policy_sha256", "target_sha256", "optimizer_state_sha256"
                ))):
            raise ValueError("Invalid offline pretraining evidence or executed update budget")


def compare_runs(left, right):
    """Compare only corresponding attempts using the same execution protocol."""
    a, b = left["reproducibility"], right["reproducibility"]
    common = (left["protocol_version"] == right["protocol_version"]
              and left["execution_environment"] == right["execution_environment"]
              and a["training_seed"] == b["training_seed"])
    if not common:
        return "UNVERIFIED", "Protocol, environment or training seed differs"
    if left.get("timeout_seconds") != right.get("timeout_seconds"):
        return "UNVERIFIED", "Attempt time allowances differ"
    if left["poc"] == right["poc"] == 1 and left["approach"] != right["approach"]:
        if any(left["configuration"][key] != right["configuration"][key]
               for key in ("env_name", "episodes")):
            return "UNVERIFIED", "Online comparison settings differ"
        matching = a["models"]["policy"] == b["models"]["policy"] and all(
            a["rng_seeds"][key] == b["rng_seeds"][key]
            for key in ("environment", "exploration", "online_replay")
        )
        return ("PASSED" if matching else "FAILED"), "Matched online initialization and seed assignments"
    if {left["poc"], right["poc"]} == {2, 3}:
        offline, hybrid = (left, right) if left["poc"] == 2 else (right, left)
        if offline["configuration"]["training_steps"] != hybrid["configuration"]["offline_training_steps"]:
            return "UNVERIFIED", "Offline update budgets differ"
        if a["dataset"]["recipe"] != b["dataset"]["recipe"]:
            return "UNVERIFIED", "Offline dataset recipes differ"
        matching = (
            a["dataset"]["content_sha256"] == b["dataset"]["content_sha256"]
            and a["models"]["policy"] == b["models"]["policy"]
            and a["rng_seeds"]["offline_replay"] == b["rng_seeds"]["offline_replay"]
            and a["offline_checkpoint"] == b["offline_checkpoint"]
        )
        return ("PASSED" if matching else "FAILED"), "Offline inputs and post-pretraining state comparison"
    return "NOT_APPLICABLE", "Attempts do not form an online or offline comparison"


class AttemptTimeout(Exception):
    """The deadline was reached at a cooperative check."""


class AttemptExecution:
    def __init__(self, timeout_seconds=None):
        if timeout_seconds is not None and (
            not math.isfinite(timeout_seconds) or timeout_seconds <= 0
        ):
            raise ValueError("timeout must be a finite positive number of seconds")
        self.timeout_seconds = timeout_seconds
        self.started = perf_counter()
        self.elapsed_seconds = None
        self.timeout_phase = None
        self.phase = "setup"
        self.progress = {}

    def check(self, elapsed=None):
        # A blocked call cannot be preempted. Record the first observed overrun
        # before unwinding, so cleanup and result publication add no timeout time.
        if self.timeout_seconds is not None:
            if elapsed is None:
                elapsed = perf_counter() - self.started
            if elapsed >= self.timeout_seconds:
                self.elapsed_seconds = elapsed
                self.timeout_phase = self.phase
                raise AttemptTimeout(f"Cooperative deadline reached during {self.phase}")

    def start_phase(self, name):
        # Attribute a deadline reached at the boundary to the preceding work.
        self.check()
        self.phase = name
        self.check()

    def counters(self):
        return self.progress.setdefault(self.phase, {
            "environment_transitions": 0,
            "completed_episodes": 0,
            "episode_rewards": [],
            "partial_episode_reward": None,
            "optimizer_updates": {},
        })

    def transition(self, reward, done):
        counts = self.counters()
        counts["environment_transitions"] += 1
        partial = counts["partial_episode_reward"]
        total = (0.0 if partial is None else partial) + float(reward)
        if done:
            counts["completed_episodes"] += 1
            counts["episode_rewards"].append(total)
            counts["partial_episode_reward"] = None
        else:
            counts["partial_episode_reward"] = total
        self.check()

    def optimizer_step(self, name):
        updates = self.counters()["optimizer_updates"]
        updates[name] = updates.get(name, 0) + 1
        self.check()

    def finish(self):
        # Use the same timestamp for the final check and reported duration.
        elapsed = perf_counter() - self.started
        self.check(elapsed)
        self.elapsed_seconds = elapsed

    def observation(self):
        elapsed = self.elapsed_seconds
        if elapsed is None:
            elapsed = perf_counter() - self.started
        return {
            "timeout_seconds": self.timeout_seconds,
            "elapsed_seconds": elapsed,
            "deadline_overrun_seconds": (
                max(0.0, elapsed - self.timeout_seconds) if self.timeout_seconds is not None else None
            ),
            "timeout_phase": self.timeout_phase,
            "progress_by_phase": self.progress,
        }


# Advisory storage thresholds use binary megabytes (MiB).
MIB = 1024 ** 2
DEFAULT_STORAGE_WARNING_MIB = 1024
DEFAULT_MIN_FREE_MIB = 256


def generated_directory_usage(root, *, count_batches=False):
    """Count directories and logical file bytes without following directory links."""
    if not root.exists():
        return 0, 0, 0
    if not root.is_dir():
        raise NotADirectoryError(f"Generated data path is not a directory: {root}")
    batches = files = size = 0

    def raise_scan_error(error):
        raise error

    for directory, _, filenames in os.walk(root, onerror=raise_scan_error):
        folder = Path(directory)
        parts = folder.relative_to(root).parts
        # The result layout is results/<environment>/poc<number>/<batch-id>.
        if count_batches and len(parts) == 3 and parts[1].startswith("poc") and parts[1][3:].isdigit():
            batches += 1
        for name in filenames:
            try:
                stat = (folder / name).lstat()
            except FileNotFoundError:
                # An active exporter may remove its own staging file during the scan.
                continue
            files += 1
            size += stat.st_size
    return batches, files, size


def report_storage(project_dir, warning_mib, min_free_mib, *, show_details=False):
    """Report a read-only snapshot and warn without blocking experiment execution."""
    results = project_dir / "results"
    datasets = project_dir / "datasets"
    try:
        batches, result_files, result_bytes = generated_directory_usage(results, count_batches=True)
        _, dataset_files, dataset_bytes = generated_directory_usage(datasets)
        # If a generated directory has not been created, its future volume is
        # the project volume. Check both paths in case they use different volumes.
        results_free = shutil.disk_usage(results if results.exists() else project_dir).free
        datasets_free = shutil.disk_usage(datasets if datasets.exists() else project_dir).free
    except (OSError, ValueError) as error:
        print(f"Storage information unavailable: {error}", file=sys.stderr)
        return 1

    total_bytes = result_bytes + dataset_bytes
    if show_details:
        print(f"Generated data in {project_dir}")
        print(f"Experimental batches: {batches}")
        print(f"Generated result files: {result_files}")
        print(f"Result directory size: {result_bytes:,} bytes ({result_bytes / MIB:.2f} MiB)")
        print(f"Dataset directory size: {dataset_bytes:,} bytes ({dataset_bytes / MIB:.2f} MiB; {dataset_files} files)")
        print(f"Total generated data: {total_bytes:,} bytes ({total_bytes / MIB:.2f} MiB)")
        print(f"Available disk space for results: {results_free / MIB:,.2f} MiB")
        print(f"Available disk space for datasets: {datasets_free / MIB:,.2f} MiB")
        print(f"Advisory thresholds: generated data > {warning_mib:g} MiB; free space < {min_free_mib:g} MiB")
    if total_bytes / MIB > warning_mib:
        print(f"Storage warning: generated data exceeds {warning_mib:g} MiB.", file=sys.stderr)
    if min(results_free, datasets_free) / MIB < min_free_mib:
        print(f"Storage warning: free disk space is below {min_free_mib:g} MiB "
              "on the results or dataset volume. Exports may fail.", file=sys.stderr)
    return 0


def parse_experiment_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Run the CartPole proof-of-concept experiments.",
        epilog=(
            'Verification example: python Prototype.py --verify-results '
            '"results/cartpole/poc1/20261204T100000000000Z-a1b2c3d4e5f6". '
            'Use the actual batch directory printed after your run.'
        ),
    )
    parser.add_argument("--poc", type=int, choices=POC_SETTINGS, help="Run just this PoC.")
    parser.add_argument(
        "--runs", type=int,
        help="Repeated executions per selected PoC (default: 1). " + REPETITION_NOTE,
    )
    parser.add_argument(
        "--timeout", type=float, metavar="SECONDS",
        help="Cooperative per-attempt deadline (default: unlimited). Blocked calls can overrun.",
    )
    parser.add_argument("--storage-info", action="store_true",
                        help="Read-only report of generated data and free disk space.")
    parser.add_argument("--storage-warning-mib", type=float, default=DEFAULT_STORAGE_WARNING_MIB,
                        metavar="MIB", help="Warn above this generated-data size (default: 1024 MiB).")
    parser.add_argument("--min-free-mib", type=float, default=DEFAULT_MIN_FREE_MIB,
                        metavar="MIB", help="Warn below this free space (default: 256 MiB).")
    parser.add_argument("--verify-results", type=Path, nargs="+", metavar="BATCH_DIR",
                        help="Read-only verification of one or more Phase 2 batch directories.")
    args = parser.parse_args(argv)
    if args.timeout is not None and (not math.isfinite(args.timeout) or args.timeout <= 0):
        parser.error("--timeout must be a finite positive number of seconds")
    for option, value in (
        ("--storage-warning-mib", args.storage_warning_mib), ("--min-free-mib", args.min_free_mib)
    ):
        if not math.isfinite(value) or value < 0:
            parser.error(f"{option} must be a finite nonnegative number of MiB")
    if args.storage_info and args.verify_results:
        parser.error("--storage-info cannot be combined with --verify-results")
    if (args.storage_info or args.verify_results) and any(
        value is not None for value in (args.poc, args.runs, args.timeout)
    ):
        parser.error("Read-only commands cannot be combined with training options")
    if args.runs is None:
        args.runs = 1
    if args.runs < 1:
        parser.error("--runs must be a positive integer")
    return args


def publish_result_file(path, contents):
    temporary_path = None
    try:
        # Stage the complete contents beside the destination so both paths are on
        # the same filesystem. Close the temporary file before publishing it.
        mode = {"mode": "wb"} if isinstance(contents, bytes) else {
            "mode": "w", "encoding": "utf-8", "newline": "",
        }
        with NamedTemporaryFile(
            **mode, dir=path.parent,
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


def run_poc_trial(poc, settings, run_index, batch_dir, metadata, records, previous_records=()):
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
            "reproducibility": {},
            "individual_verification": {"status": "UNVERIFIED"},
            "cross_run_verification": {"status": "UNVERIFIED", "reason": "No compatible saved counterpart"},
        }
        interruption = None
        print(f"\nPoC {poc} | Run {run_index} | {approach.replace('_', ' ')}")
        execution = AttemptExecution(metadata.get("timeout_seconds"))
        try:
            execution.check()
            if poc == 1:
                # PoC 1: Pure Online Learning
                # Fixed-frequency control group and change-aware policy update group.
                rewards, updates = run_poc1_pure_online(**config, run_index=run_index, evidence=record["reproducibility"], execution=execution)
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
                result = runner(**config, run_index=run_index, evidence=record["reproducibility"], execution=execution)
                metrics = {
                    "stable_rewards": [float(reward) for reward in result["stable_rewards"]],
                    "shifted_rewards": [float(reward) for reward in result["shifted_rewards"]],
                    "stable_average": float(result["stable_average"]),
                    "shifted_average": float(result["shifted_average"]),
                    "policy_updates": int(result["policy_updates"]),
                }
                if poc == 3:
                    metrics["training_rewards"] = [float(reward) for reward in result["online_rewards"]]

            # Keep the measured values even if validation fails. Represent non-finite
            # values as strings in the failure record so strict JSON remains valid.
            record["metrics"] = json.loads(json.dumps(metrics), parse_constant=str)
            execution.start_phase("pre_export_validation")
            try:
                json.dumps(metrics, allow_nan=False)
                validate_completed_run(record)
            except (ValueError, TypeError, KeyError) as error:
                record["individual_verification"] = {"status": "FAILED", "reason": str(error)}
                raise
            record["individual_verification"] = {"status": "PASSED"}
            for other in (*previous_records, *records):
                if (other["status"] != "completed" or other["export_status"] != "saved"
                        or other["run_index"] != run_index):
                    continue
                status, reason = compare_runs(other, record)
                if status not in ("PASSED", "FAILED"):
                    continue
                record["cross_run_verification"] = {
                    "status": status, "reason": reason, "counterpart_poc": other["poc"],
                    "counterpart_approach": other["approach"], "counterpart_batch": other["batch_id"],
                }
                if status == "FAILED":
                    raise ValueError(reason)
            execution.finish()
            record["status"] = "completed"
        except AttemptTimeout as error:
            record.update(status="timeout", error={"type": "AttemptTimeout", "message": str(error)})
            print(f"Run timed out: {error}", file=sys.stderr)
        except KeyboardInterrupt as error:
            interruption = error
            record.update(status="interrupted", error={"type": "KeyboardInterrupt", "message": "Ctrl+C"})
        except Exception as error:
            models = record["reproducibility"].get("models", {})
            if (any(model["status"] == "FAILED" for model in models.values())
                    or isinstance(error, (BadZipFile, EOFError))
                    or (isinstance(error, ValueError) and "dataset" in record["reproducibility"]
                        and "content_sha256" not in record["reproducibility"]["dataset"])):
                record["individual_verification"] = {"status": "FAILED", "reason": str(error)}
            record.update(
                status="failed",
                error={"type": type(error).__name__, "message": str(error)},
            )
            print(f"Run failed ({type(error).__name__}): {error}", file=sys.stderr)

        attempt_observation = execution.observation()
        attempt_observation["termination_reason"] = (
            record["error"]["message"] if "error" in record else "Configured budget completed"
        )
        # Failure evidence may contain non-finite values; keep them as strings for strict JSON.
        record["attempt_execution"] = json.loads(json.dumps(attempt_observation), parse_constant=str)
        allowance = attempt_observation["timeout_seconds"]
        allowance_text = "Unlimited" if allowance is None else f"{allowance:g} s"
        elapsed = attempt_observation["elapsed_seconds"]
        duration_line = (
            f"Attempt {record['status'].upper()} | total execution: {elapsed:.3f} s "
            f"| timeout allowance: {allowance_text}"
        )
        if record["status"] == "timeout":
            duration_line += f" | deadline overrun: {attempt_observation['deadline_overrun_seconds']:.3f} s"
        print(duration_line)
        if record["status"] != "completed":
            record["reproducibility"] = json.loads(
                json.dumps(record["reproducibility"]), parse_constant=str
            )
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
    # Refuse mixed protocols instead of producing a misleading aggregate.
    if any(record["protocol_version"] != metadata["protocol_version"] for record in records):
        raise ValueError("Cannot aggregate incompatible experimental protocols")
    if any(record.get("timeout_seconds") != metadata.get("timeout_seconds") for record in records):
        raise ValueError("Cannot aggregate different attempt time allowances")
    # A result is usable only if computation finished and its JSON was published.
    saved_results = [
        record for record in records
        if record["status"] == "completed" and record["export_status"] == "saved"
        and record["individual_verification"]["status"] == "PASSED"
        and record["cross_run_verification"]["status"] != "FAILED"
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
        completed = sum(record["status"] == "completed" for record in attempts)
        row = {
            "batch_id": metadata["batch_id"],
            "poc": poc,
            "protocol_version": metadata["protocol_version"],
            "approach": approach,
            "planned_runs": metadata["requested_runs"],
            "timeout_seconds": metadata.get("timeout_seconds"),
            "batch_wall_seconds": metadata.get("batch_wall_seconds"),
            "attempted": len(attempts),
            "completed": completed,
            "completion_rate": completed / metadata["requested_runs"],
            "saved_json": sum(record["export_status"] == "saved" for record in attempts),
            "export_failed": sum(record["export_status"] == "failed" for record in attempts),
            "export_interrupted": sum(record["export_status"] == "interrupted" for record in attempts),
            "unsaved_run_indices": " ".join(str(record["run_index"]) for record in unsaved),
            "aggregate_runs": len(usable),
            "statistics_scope": "per approach, saved completed runs only; unsuccessful attempts excluded",
            "failed": sum(record["status"] == "failed" for record in attempts),
            "timeouts": sum(record["status"] == "timeout" for record in attempts),
            "interrupted": sum(record["status"] == "interrupted" for record in attempts),
            "complete_pair_indices": " ".join(map(str, complete_pairs)),
            "incomplete_pair_indices": " ".join(map(str, incomplete_pairs)),
            "repetition_note": REPETITION_NOTE,
        }
        for metric in metric_names:
            values = [record["metrics"][metric] for record in usable if metric in record["metrics"]]
            row[f"{metric}_mean"] = mean(values) if values else None
            row[f"{metric}_std"] = stdev(values) if len(values) > 1 else None
        # Older records may lack attempt timing. Count only measured, valid completions.
        durations = [
            record["attempt_execution"]["elapsed_seconds"] for record in usable
            if record.get("attempt_execution", {}).get("elapsed_seconds") is not None
        ]
        row.update(
            duration_samples=len(durations),
            attempt_seconds_mean=mean(durations) if durations else None,
            attempt_seconds_std=stdev(durations) if len(durations) > 1 else None,
            attempt_seconds_min=min(durations) if durations else None,
            attempt_seconds_max=max(durations) if durations else None,
        )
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
            f"{row['failed']} failed, {row['timeouts']} timed out, {row['interrupted']} interrupted "
            f"({row['completion_rate']:.1%} completed)"
        )
        print(
            f"  JSON: {row['saved_json']} saved, {row['export_failed']} failed, "
            f"{row['export_interrupted']} interrupted. "
            f"Per-approach statistics use {row['aggregate_runs']} saved completed runs."
        )
        if row["duration_samples"]:
            spread = row["attempt_seconds_std"]
            spread_text = f"{spread:.3f} s" if spread is not None else "unavailable"
            print(
                f"  Total execution ({row['duration_samples']} measured completions): "
                f"mean {row['attempt_seconds_mean']:.3f} s, sample SD {spread_text}, "
                f"min {row['attempt_seconds_min']:.3f} s, max {row['attempt_seconds_max']:.3f} s"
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


def verify_saved_results(batch_dirs):
    """Read Phase 2 artifacts, check existing statistics and compare matching runs.

    Supply each batch directory separately. A missing artifact or counterpart
    leaves that check UNVERIFIED. This checker never trains or rewrites results.
    """
    records = []
    failed = False
    unverified = False
    for folder in batch_dirs:
        try:
            if "<" in str(folder) or ">" in str(folder):
                raise ValueError(
                    "Replace the placeholder with the actual batch directory printed after your run"
                )
            if not folder.exists():
                raise ValueError("Batch directory does not exist. Check the path and working directory")
            if not folder.is_dir():
                raise ValueError("Expected a batch directory, not a result file")
            summary_path = folder / "summary.csv"
            if not summary_path.is_file():
                raise ValueError("summary.csv is missing. Select the batch subdirectory inside the PoC folder")
            with summary_path.open(encoding="utf-8", newline="") as source:
                rows = list(csv.DictReader(source))
            if not rows or any(row.get("protocol_version") != PROTOCOL_VERSION for row in rows):
                raise ValueError("Unsupported or missing CSV protocol")
            batch_records = []
            # Wall time spans the invocation's work, including unsuccessful attempts
            # and export of run logs. It cannot be reconstructed by summing runs.
            batch_wall = rows[0].get("batch_wall_seconds") or ""
            batch_metadata_path = folder / "batch.json"
            if batch_wall or batch_metadata_path.exists():
                wall_seconds = float(batch_wall)
                if not math.isfinite(wall_seconds) or wall_seconds < 0:
                    raise ValueError("Invalid batch wall-clock duration")
                batch_metadata = json.loads(batch_metadata_path.read_text(encoding="utf-8"))
                if (batch_metadata["batch_id"] != rows[0]["batch_id"]
                        or batch_metadata["protocol_version"] != PROTOCOL_VERSION
                        or batch_metadata["poc"] != int(rows[0]["poc"])
                        or batch_metadata["batch_wall_seconds"] != wall_seconds):
                    raise ValueError("CSV batch wall-clock duration or identity differs from batch.json")
            batch_environment = None
            batch_allowance = rows[0].get("timeout_seconds") or ""
            allowance = float(batch_allowance) if batch_allowance else None
            if allowance is not None and (not math.isfinite(allowance) or allowance <= 0):
                raise ValueError("Invalid CSV timeout allowance")
            configurations = {}
            dataset_digests = {}
            for path in sorted(folder.glob("run_*.json")):
                def reject_nonfinite(token):
                    raise ValueError(f"Non-finite JSON number: {token}")
                try:
                    record = json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_nonfinite)
                    if (record["protocol_version"] != PROTOCOL_VERSION or record["export_status"] != "saved"
                            or record["batch_id"] != rows[0]["batch_id"]
                            or record["poc"] != int(rows[0]["poc"])
                            or record["requested_runs"] != int(rows[0]["planned_runs"])
                            or not 1 <= record["run_index"] <= record["requested_runs"]
                            or record["approach"] not in POC_APPROACHES[record["poc"]]):
                        raise ValueError("Record does not belong to this Phase 2 batch")
                    if batch_environment is None:
                        batch_environment = record["execution_environment"]
                    if (record["execution_environment"] != batch_environment
                            or configurations.setdefault(record["approach"], record["configuration"])
                            != record["configuration"]):
                        raise ValueError("Incompatible execution environment or configuration in batch")
                    if record.get("timeout_seconds") != allowance:
                        raise ValueError("Record timeout allowance differs from CSV")
                    # Earlier Phase 2 records were unlimited and have no timing block.
                    timing = record.get("attempt_execution")
                    if timing is None and (allowance is not None or record["status"] == "timeout"):
                        raise ValueError("Missing attempt timing evidence")
                    if timing is not None:
                        elapsed = timing["elapsed_seconds"]
                        overrun = max(0.0, elapsed - allowance) if allowance is not None else None
                        if (timing["timeout_seconds"] != allowance or not math.isfinite(elapsed)
                                or elapsed < 0 or timing["deadline_overrun_seconds"] != overrun):
                            raise ValueError("Invalid attempt timing evidence")
                        if record["status"] == "timeout" and (
                            allowance is None or elapsed < allowance or not timing["timeout_phase"]
                        ):
                            raise ValueError("Invalid timeout classification")
                        if record["status"] == "completed" and (
                            timing["timeout_phase"] is not None
                            or (allowance is not None and elapsed >= allowance)
                        ):
                            raise ValueError("Completed attempt exceeded its allowance")
                    batch_records.append(record)
                    if record["status"] != "completed":
                        if record["status"] not in ("failed", "interrupted", "timeout"):
                            raise ValueError("Unknown attempt status")
                        for verification in ("individual_verification", "cross_run_verification"):
                            if record[verification]["status"] == "FAILED":
                                print(f"{path.name}: FAILED ({record[verification]['reason']})", file=sys.stderr)
                                failed = True
                        print(f"{path.name}: NOT_APPLICABLE (attempt {record['status']} excluded from statistics)")
                        continue
                    validate_completed_run(record)
                    if (record["individual_verification"]["status"] != "PASSED"
                            or record["cross_run_verification"]["status"] not in (
                                "PASSED", "UNVERIFIED", "NOT_APPLICABLE"
                            )):
                        raise ValueError("Completed record has invalid verification status")
                    dataset = record["reproducibility"].get("dataset")
                    if dataset:
                        artifact = Path(dataset["path"])
                        if artifact.is_file():
                            key = (artifact, dataset["file_sha256"], dataset["content_sha256"],
                                   json.dumps(dataset["recipe"], sort_keys=True),
                                   dataset["state_dim"], dataset["action_dim"])
                            if key not in dataset_digests:
                                data = artifact.read_bytes()
                                if hashlib.sha256(data).hexdigest() != dataset["file_sha256"]:
                                    raise ValueError("Dataset file checksum mismatch")
                                _, checksum = read_offline_dataset(
                                    data, dataset["recipe"], dataset["state_dim"], dataset["action_dim"]
                                )
                                if checksum != dataset["content_sha256"]:
                                    raise ValueError("Dataset record checksum mismatch")
                                dataset_digests[key] = True
                        else:
                            print(f"{path.name}: UNVERIFIED (dataset file unavailable)")
                            unverified = True
                    records.append(record)
                except (OSError, ValueError, TypeError, KeyError, BadZipFile, EOFError) as error:
                    print(f"{path}: FAILED ({error})", file=sys.stderr)
                    failed = True

            row_names = [row["approach"] for row in rows]
            if tuple(row_names) != POC_APPROACHES[int(rows[0]["poc"])]:
                raise ValueError("CSV approach rows are missing or duplicated")
            attempt_keys = {(record["run_index"], record["approach"]) for record in batch_records}
            if len(attempt_keys) != len(batch_records):
                raise ValueError("Duplicate attempt records")
            usable_arms = {}
            attempted_indices = set()
            for row in rows:
                saved = [r for r in batch_records if r["approach"] == row["approach"]]
                usable = [r for r in saved if r["status"] == "completed"]
                if ((row.get("batch_wall_seconds") or "") != batch_wall
                        or (row.get("timeout_seconds") or "") != batch_allowance
                        or row["batch_id"] != rows[0]["batch_id"] or row["poc"] != rows[0]["poc"]
                        or row["planned_runs"] != rows[0]["planned_runs"]
                        or int(row["saved_json"]) != len(saved) or int(row["aggregate_runs"]) != len(usable)):
                    raise ValueError("CSV batch identity or saved-run counts do not match JSON")
                missing_indices = [int(i) for i in row["unsaved_run_indices"].split()]
                if (len(set(missing_indices)) != len(missing_indices)
                        or any(not 1 <= i <= int(row["planned_runs"]) for i in missing_indices)
                        or set(missing_indices) & {r["run_index"] for r in saved}
                        or len(missing_indices) != int(row["export_failed"]) + int(row["export_interrupted"])
                        or int(row["attempted"]) != len(saved) + len(missing_indices)
                        or int(row["attempted"]) != sum(int(row[key]) for key in (
                            "completed", "failed", "interrupted"
                        )) + int(row.get("timeouts", 0))):
                    raise ValueError("Inconsistent CSV attempt counts")
                if "completion_rate" in row and not math.isclose(
                    float(row["completion_rate"]), int(row["completed"]) / int(row["planned_runs"])
                ):
                    raise ValueError("Inconsistent CSV completion rate")
                for status in ("completed", "failed", "interrupted", "timeout"):
                    observed = sum(r["status"] == status for r in saved)
                    column = "timeouts" if status == "timeout" else status
                    if not observed <= int(row.get(column, 0)) <= observed + len(missing_indices):
                        raise ValueError(f"Inconsistent CSV {status} count")
                if missing_indices:
                    unverified = True
                    print(f"{folder} / {row['approach']}: UNVERIFIED (unsaved attempts)")
                attempted_indices.update(missing_indices)
                attempted_indices.update(r["run_index"] for r in saved)
                for r in usable:
                    usable_arms.setdefault(r["run_index"], set()).add(r["approach"])
                for metric in ("policy_updates", "last_10_training_average", "stable_average", "shifted_average"):
                    values = [r["metrics"][metric] for r in usable if metric in r["metrics"]]
                    # Recalculate directly from saved samples, without calling the batch writer.
                    for suffix, value in (
                        ("mean", float(np.mean(values)) if values else None),
                        ("std", float(np.std(values, ddof=1)) if len(values) > 1 else None),
                    ):
                        actual = row[f"{metric}_{suffix}"]
                        if (value is None and actual != "") or (
                            value is not None and (not actual or not np.isclose(float(actual), value, rtol=1e-12, atol=1e-12))
                        ):
                            raise ValueError(f"CSV {row['approach']} {metric}_{suffix} differs from JSON")
                duration_fields = {
                    "duration_samples", "attempt_seconds_mean", "attempt_seconds_std",
                    "attempt_seconds_min", "attempt_seconds_max",
                }
                if duration_fields & row.keys():
                    # Independently recalculate from measured completed attempts.
                    # Historical summaries without these fields remain readable.
                    durations = [
                        r["attempt_execution"]["elapsed_seconds"] for r in usable
                        if r.get("attempt_execution", {}).get("elapsed_seconds") is not None
                    ]
                    if int(row["duration_samples"]) != len(durations):
                        raise ValueError(f"CSV {row['approach']} duration count differs from JSON")
                    for suffix, expected in (
                        ("mean", float(np.mean(durations)) if durations else None),
                        ("std", float(np.std(durations, ddof=1)) if len(durations) > 1 else None),
                        ("min", min(durations) if durations else None),
                        ("max", max(durations) if durations else None),
                    ):
                        actual = row[f"attempt_seconds_{suffix}"]
                        if (expected is None and actual != "") or (
                            expected is not None and (not actual or not math.isclose(
                                float(actual), expected, rel_tol=1e-12, abs_tol=1e-12
                            ))
                        ):
                            raise ValueError(f"CSV {row['approach']} attempt duration {suffix} differs from JSON")
            if rows[0]["poc"] == "1":
                complete = sorted(i for i, arms in usable_arms.items() if arms == set(POC_APPROACHES[1]))
                incomplete = sorted(attempted_indices - set(complete))
                if any(row["complete_pair_indices"] != " ".join(map(str, complete))
                       or row["incomplete_pair_indices"] != " ".join(map(str, incomplete)) for row in rows):
                    raise ValueError("CSV pair indices differ from attempt evidence")
            print(f"{folder}: PASSED (saved aggregate consistency)")
        except (OSError, ValueError, TypeError, KeyError, BadZipFile, EOFError) as error:
            print(f"{folder}: FAILED ({error})", file=sys.stderr)
            failed = True

    # A run can have multiple candidate counterparts across independent batches.
    # Only configured online pairs or offline/hybrid pairs are candidates.
    compared = set()
    for index, left in enumerate(records):
        for other_index in range(index + 1, len(records)):
            right = records[other_index]
            if left["run_index"] != right["run_index"]:
                continue
            status, reason = compare_runs(left, right)
            if status in ("PASSED", "FAILED"):
                print(f"Run {left['run_index']} {left['approach']} / {right['approach']}: {status} ({reason})")
                compared.update((index, other_index))
                failed |= status == "FAILED"
    for index, record in enumerate(records):
        if index not in compared:
            print(f"{record['batch_id']} run {record['run_index']} {record['approach']}: "
                  "UNVERIFIED (no compatible counterpart supplied)")
            unverified = True
    # A missing counterpart is expected when checking just one offline or hybrid batch.
    print("Verification: " + ("FAILED" if failed else "UNVERIFIED" if unverified else "PASSED"))
    return int(failed)


def main(argv=None):
    args = parse_experiment_args(argv)
    if args.verify_results:
        return verify_saved_results(args.verify_results)
    project_dir = Path(__file__).resolve().parent
    if args.storage_info:
        return report_storage(project_dir, args.storage_warning_mib, args.min_free_mib, show_details=True)

    # Storage warnings are advisory. Actual export errors still use the normal
    # publication and failure reporting path.
    report_storage(project_dir, args.storage_warning_mib, args.min_free_mib)

    # Selection of PoCs to test and experiment with
    RUN_POC1 = True
    RUN_POC2 = True
    RUN_POC3 = True
    default_selection = {1: RUN_POC1, 2: RUN_POC2, 3: RUN_POC3}
    selected = [args.poc] if args.poc is not None else [
        poc for poc, enabled in default_selection.items() if enabled
    ]

    # Batch wall time includes setup and per-attempt publication, but excludes
    # publication of the batch metadata and final summary reports.
    batch_started = perf_counter()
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
        "timeout_seconds": args.timeout,
        "repetition_note": REPETITION_NOTE,
        "protocol_version": PROTOCOL_VERSION,
        "execution_environment": execution_environment(),
        "git": git,
    }
    print(REPETITION_NOTE)
    if args.timeout is not None:
        print(f"Cooperative allowance: {args.timeout:g} seconds per attempt. Blocked calls can overrun.")

    # Store experiment results for later comparison
    batches = {}
    exit_code = 0
    try:
        for poc in selected:
            batch_dir = project_dir / "results" / "cartpole" / f"poc{poc}" / batch_id
            batch_dir.mkdir(parents=True, exist_ok=False)
            records = []
            previous_records = [record for _, earlier in batches.values() for record in earlier]
            batches[poc] = (batch_dir, records)
            for run_index in range(1, args.runs + 1):
                run_poc_trial(poc, POC_SETTINGS[poc], run_index, batch_dir, metadata, records, previous_records)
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
    metadata["batch_wall_seconds"] = perf_counter() - batch_started
    metadata["batch_finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    print(f"\nExperiment summary | batch wall time: {metadata['batch_wall_seconds']:.3f} s")
    for poc, (batch_dir, records) in batches.items():
        try:
            batch_record = {**metadata, "poc": poc}
            try:
                publish_result_file(
                    batch_dir / "batch.json", json.dumps(batch_record, indent=2, allow_nan=False) + "\n"
                )
            except OSError as error:
                print(f"Batch metadata export failed: {error}", file=sys.stderr)
                if exit_code != 130:
                    exit_code = 1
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
