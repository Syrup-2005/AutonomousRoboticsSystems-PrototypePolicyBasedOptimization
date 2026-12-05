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
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
from importlib.metadata import version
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
Gymnasium CartPole-v1 (mass and gravity)
Gymnasium BipedalWalker-v3 (scaled motor commands, normal terrain)

Learning Algorithms:
Deep Q-Network (DQN) for CartPole
Soft Actor-Critic (SAC) for BipedalWalker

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
    
PoC 4 - Walker online SAC with fixed-frequency and change-aware updates.
PoC 5 - Walker offline SAC from a verified nominal dataset.
PoC 6 - Walker offline SAC pretraining followed by fixed-frequency online fine-tuning.

Limitations:

PoC 1 - Pure Online Learning
    The historical episode protocol can expose approaches to different interaction counts.
    Use the transition protocol for matched training exposure.
    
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
    5. Training-only CPU wall time

---------------------------------------------======
"""

# Experimental protocol settings.
PROTOCOL_VERSION = "cartpole-phase2-v1"
# Measurement changes must not change the protocol string used to derive seeds.
MEASUREMENT_SCHEMA = "cartpole-counters-v1"
TIMING_SCHEMA = "cartpole-training-timing-v1"
ADAPTATION_SCHEMA = "cartpole-poc1-recovery-v1"
POC1_CHECKPOINTS = (60, 65, 70, 80, 100, 120)
# The pilot reached episode 60 at 3,256 and 3,754 transitions. Use a common
# nearby boundary, and cap both full runs near the lower historical exposure.
POC1_TRANSITION_SETTINGS = {
    "transition_budget": 10500,
    "shift_transition": 3500,
    "evaluation_transitions": [4000, 4500, 5500, 7500, 10500],
}
POC1_EVALUATION_SEEDS = tuple(range(2001, 2011))
RECOVERY_FRACTION = 0.9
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
        # An attempt starts when this method is entered, even if replay is too small.
        if execution is not None:
            execution.counters()["attempted_policy_updates"] += 1
        # Set limiter for memory consumption
        # Do not perform an update if buffer contains fewer transitions than the mini-batch size
        if len(buffer) < batch_size:
            if execution is not None:
                execution.counters()["skipped_policy_updates"] += 1
            return 0.0
        
        timing_start = perf_counter() if execution is not None and execution.training_timing_enabled else None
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
        if timing_start is not None:
            execution.record_component("dqn", timing_start)
        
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
    
    with execution.training_segment():
        # Run offline optimization loop for a fixed number of gradient update steps
        for step in range(training_steps):
            # Sample a batch and update the policy
            execution.schedule_policy_updates(1)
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
                execution.transition(reward, done, shifted=env.is_shifted)
            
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
# PoC 1 keeps up to 20,000 transitions in replay. Episode and transition training budgets are separate.

# Basically, it checks if throttling or boosting during environmental shifts can reduce gradient steps
# Change CartPole's total mass, center of mass & inertia to simulate adaptability **
# Goal is to reduce policy updates
# The CLI records attempt duration and measures training-only wall time when CPU timing is enabled.

def evaluate_poc1_checkpoint(agent, env_name, episode, execution, adaptation, *, shifted=None, role=None):
    """Probe the current greedy policy without changing its weights or training RNG."""
    checkpoint = {
        "episode": episode,
        "training_transitions": execution.counters()["environment_transitions"],
        "shifted": episode > 60 if shifted is None else shifted,
        "status": "incomplete",
    }
    if role is not None:
        checkpoint["role"] = role
    adaptation["checkpoints"].append(checkpoint)
    started = perf_counter()
    try:
        returns, average = evaluate_agent(
            agent, env_name=env_name, shifted=checkpoint["shifted"],
            seeds=adaptation["evaluation_seeds"], execution=execution,
        )
        checkpoint.update(status="completed", returns=returns, mean_return=average)
    finally:
        elapsed = perf_counter() - started
        checkpoint["evaluation_seconds"] = elapsed
        # Keep the attempt deadline active during evaluation, while removing
        # evaluation wall time from the enclosing online training timer.
        segment = execution.training_segments.get("online_training")
        if segment is not None:
            segment["evaluation_seconds"] = segment.get("evaluation_seconds", 0.0) + elapsed
        execution.phase = "online_training"


def run_poc1_pure_online(env_name="CartPole-v1", episodes=120, change_aware=False,
                         *, run_index=1, evidence=None, execution=None, transition_budget=None,
                         shift_transition=None, evaluation_transitions=None):
    execution = execution or AttemptExecution()
    evidence = {} if evidence is None else evidence
    if transition_budget is not None:
        validate_transition_settings(transition_budget, shift_transition, evaluation_transitions)
    seeds = prepare_attempt(1, run_index, evidence, change_aware=change_aware)
    adaptation = {
        "schema": ADAPTATION_SCHEMA,
        "evaluation_seeds": list(POC1_EVALUATION_SEEDS),
        "checkpoints": [],
        "shift": None,
        "indicators": (
            {"warmup_transitions": 500, "threshold": 0.08, "eligible_pre_shift_transitions": 0,
             "pre_shift_triggers": 0, "first_post_shift_trigger": None}
            if change_aware else None
        ),
    }
    evidence["poc1_adaptation"] = adaptation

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
        with execution.training_segment():
            # A transition-budget run can finish inside an episode. It does not
            # create an artificial terminal transition or reset at the shift.
            for ep in range(transition_budget if transition_budget is not None else episodes):
                if transition_budget is not None and total_steps == transition_budget:
                    break

                # Trigger non-stationary shift at episode 60
                if transition_budget is None and ep == 60:
                    env.trigger_shift(masspole_factor=3.5, gravity_factor=1.5)
                    adaptation["shift"] = {
                        "before_episode": ep + 1,
                        "training_transitions_before_shift": execution.counters()["environment_transitions"],
                    }

                # Seed the first episode to enforce identical start across runs
                if ep == 0:
                    obs, _ = env.reset(seed=seeds["environment"])
                else:
                    obs, _ = env.reset()

                ep_reward = 0.0
                done = False

                # Step-level interaction loop within an episode
                while not done and (transition_budget is None or total_steps < transition_budget):
                    execution.check()
                    if transition_budget is not None:
                        if total_steps == shift_transition:
                            # Both probes see the very same pre-adaptation weights.
                            evaluate_poc1_checkpoint(
                                agent, env_name, ep, execution, adaptation, shifted=False, role="nominal_baseline"
                            )
                            evaluate_poc1_checkpoint(
                                agent, env_name, ep, execution, adaptation, shifted=True, role="immediate_shifted"
                            )
                            env.trigger_shift(masspole_factor=3.5, gravity_factor=1.5)
                            adaptation["shift"] = {
                                "before_episode": ep + 1,
                                "training_transitions_before_shift": total_steps,
                            }
                        elif total_steps in evaluation_transitions:
                            evaluate_poc1_checkpoint(
                                agent, env_name, ep, execution, adaptation, shifted=True, role="post_shift"
                            )
                    # Select action via epsilon-greedy strategy
                    action = agent.select_action(obs, epsilon)

                    # Step the environment with chosen action
                    next_obs, reward, terminated, truncated, _ = env.step(action)
                    done = terminated or truncated
                    mixed = (
                        transition_budget is not None and env.is_shifted
                        and total_steps - execution.counters()["partial_episode_transitions"] < shift_transition
                    )
                    execution.transition(reward, done, shifted=env.is_shifted, mixed=mixed)

                    # Store transition in live online replay buffer
                    online_buffer.push(obs, action, reward, next_obs, done)

                    total_steps += 1

                    # Change-aware policy update scheduling
                    if change_aware:

                        # Calculate prediction error before training predictor
                        inference_start = perf_counter() if execution.training_timing_enabled else None
                        pred_error = dynamics_predictor.compute_residual_error(
                            obs, action, next_obs
                        )

                        if inference_start is not None:
                            execution.record_component("predictor_inference", inference_start)

                        # Train dynamics model online
                        predictor_start = perf_counter() if execution.training_timing_enabled else None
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
                        if predictor_start is not None:
                            execution.record_component("predictor_training", predictor_start)
                        execution.optimizer_step("predictor")

                        # Observe the existing threshold decision without changing the scheduler.
                        if total_steps > detector_warmup_steps:
                            indicators = adaptation["indicators"]
                            if not env.is_shifted:
                                indicators["eligible_pre_shift_transitions"] += 1
                                indicators["pre_shift_triggers"] += int(pred_error > error_threshold)
                            elif pred_error > error_threshold and indicators["first_post_shift_trigger"] is None:
                                indicators["first_post_shift_trigger"] = {
                                    "episode": ep + 1, "training_transition": total_steps,
                                }

                        # Give the predictor time to learn normal dynamics
                        if total_steps <= detector_warmup_steps:

                            # Continue normal policy learning during warmup
                            execution.schedule_policy_updates(1)
                            agent.update_policy(online_buffer, execution=execution)

                        # Adjust policy updates according to prediction error
                        elif pred_error > error_threshold:

                            execution.schedule_policy_updates(2)
                            for _ in range(2):
                                agent.update_policy(online_buffer, execution=execution)

                        # Low prediction error throttles updates to 25% frequency (saves 75% computational updates)
                        elif scheduler_rng.random() < 0.25:

                            execution.schedule_policy_updates(1)
                            agent.update_policy(online_buffer, execution=execution)

                    else:

                        # Control group: update policy every step
                        execution.schedule_policy_updates(1)
                        agent.update_policy(online_buffer, execution=execution)

                    # Advance state and accumulate reward
                    obs = next_obs
                    ep_reward += float(reward)

                if not done:
                    break

                # Epsilon decay
                epsilon = max(min_eps, epsilon * eps_decay)

                # Synchronize target network every 5 episodes
                if ep % 5 == 0:
                    agent.sync_target()

                rewards_history.append(ep_reward)
                if transition_budget is None and ep + 1 in POC1_CHECKPOINTS:
                    evaluate_poc1_checkpoint(agent, env_name, ep + 1, execution, adaptation)
            if transition_budget is not None:
                evaluate_poc1_checkpoint(
                    agent, env_name, len(rewards_history), execution, adaptation, shifted=True, role="post_shift"
                )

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
        with execution.training_segment():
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
                    execution.transition(reward, done, shifted=env.is_shifted)

                    # Store new experience gained
                    online_buffer.push(obs, action, reward, next_obs, done)

                    # Update the policy using the combined replay buffer
                    execution.schedule_policy_updates(1)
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
#------------------------------------------------------------------------------------
# BipedalWalker continuous-action components and online SAC (PoC 4)
# SAC: Haarnoja et al., Soft Actor-Critic Algorithms and Applications, arXiv:1812.05905.

WALKER_SCHEMA = "bipedalwalker-online-v1"
WALKER_DEFAULTS = {
    "steps": 300000, "shift_step": 200000, "eval_interval": 25000, "warmup": 2000,
    "width": 256, "batch_size": 256, "lr": 3e-4, "gamma": 0.99, "tau": 0.005,
    "action_scale": 0.7, "eval_seeds": list(range(2001, 2011)),
    "detector_quantile": 0.95, "scale_floor": 0.01, "meaningful_return": 200.0,
}
WALKER_APPROACHES = ("fixed_frequency", "change_aware")


class WalkerCommandScale(gym.ActionWrapper):
    def __init__(self, env, shifted_scale=0.7):
        super().__init__(env)
        self.scale = 1.0
        self.shifted_scale = shifted_scale

    def action(self, command):
        # Only the simulator sees the scaled command. Replay and prediction
        # retain the original command so the perturbation remains observable.
        return np.asarray(command * self.scale, dtype=np.float32)

    def shift(self):
        self.scale = self.shifted_scale


def make_walker(scale):
    env = WalkerCommandScale(gym.make("BipedalWalker-v3", hardcore=False), scale)
    obs, actions = env.observation_space, env.action_space
    if (not isinstance(obs, Box) or obs.shape != (24,) or not isinstance(actions, Box)
            or actions.shape != (4,) or not np.all(actions.low == -1) or not np.all(actions.high == 1)):
        env.close()
        raise ValueError("Expected BipedalWalker-v3 observations (24,) and actions (4,) in [-1, 1]")
    return env


class WalkerReplay:
    def __init__(self, capacity):
        self.observation = np.empty((capacity, 24), dtype=np.float32)
        self.command = np.empty((capacity, 4), dtype=np.float32)
        self.reward = np.empty((capacity, 1), dtype=np.float32)
        self.next_observation = np.empty_like(self.observation)
        self.terminal = np.empty_like(self.reward)
        self.size = self.position = 0

    def append(self, observation, command, reward, next_observation, terminated):
        i = self.position
        self.observation[i] = observation
        self.command[i] = command
        self.reward[i] = reward
        self.next_observation[i] = next_observation
        # The time limit ends the rollout but does not mask the SAC target.
        self.terminal[i] = terminated
        self.position = (i + 1) % len(self.reward)
        self.size = min(self.size + 1, len(self.reward))

    def sample(self, count, rng):
        indices = rng.integers(self.size, size=count)
        return tuple(torch.as_tensor(x[indices], device=device) for x in (
            self.observation, self.command, self.reward, self.next_observation, self.terminal
        ))


def walker_mlp(inputs, outputs, width):
    return nn.Sequential(nn.Linear(inputs, width), nn.ReLU(), nn.Linear(width, width),
                         nn.ReLU(), nn.Linear(width, outputs))


class WalkerActor(nn.Module):
    def __init__(self, state_dim, width):
        super().__init__()
        self.net = walker_mlp(state_dim, 8, width)

    def forward(self, states, rng=None):
        location, log_std = self.net(states).chunk(2, dim=-1)
        if rng is None:
            return torch.tanh(location), None
        log_std = log_std.clamp(-20, 2)
        noise = torch.randn(location.shape, device=location.device, generator=rng)
        raw = location + noise * log_std.exp()
        gaussian_log_prob = -0.5 * noise.square() - log_std - 0.5 * math.log(2 * math.pi)
        # Numerically stable log of the tanh Jacobian correction.
        correction = 2 * (math.log(2) - raw - nn.functional.softplus(-2 * raw))
        return torch.tanh(raw), (gaussian_log_prob - correction).sum(dim=-1, keepdim=True)


class WalkerCritics(nn.Module):
    def __init__(self, state_dim, width):
        super().__init__()
        self.first = walker_mlp(state_dim + 4, 1, width)
        self.second = walker_mlp(state_dim + 4, 1, width)

    def forward(self, states, actions):
        inputs = torch.cat((states, actions), dim=-1)
        return self.first(inputs), self.second(inputs)


class WalkerPredictor(nn.Module):
    def __init__(self, state_dim, width):
        super().__init__()
        self.net = walker_mlp(state_dim + 4, state_dim, width)

    def forward(self, states, actions):
        return self.net(torch.cat((states, actions), dim=-1))


class WalkerSAC:
    def __init__(self, settings, fingerprints):
        self.actor, actor_ref = initial_model(WalkerActor, 24, settings["width"], 44)
        self.critics, critic_ref = initial_model(WalkerCritics, 24, settings["width"], 45)
        self.targets = deepcopy(self.critics).requires_grad_(False)
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=settings["lr"])
        self.critic_optimizer = optim.Adam(self.critics.parameters(), lr=settings["lr"])
        self.log_alpha = torch.tensor(math.log(0.2), device=device, requires_grad=True)
        self.alpha_optimizer = optim.Adam([self.log_alpha], lr=settings["lr"])
        verify_initial_model(fingerprints, "actor", self.actor, actor_ref, 44, self.actor_optimizer)
        verify_initial_model(fingerprints, "critics", self.critics, critic_ref, 45, self.critic_optimizer)
        verify_initial_model(fingerprints, "targets", self.targets, critic_ref, 45)
        self.gamma = settings["gamma"]
        self.tau = settings["tau"]

    @torch.no_grad()
    def action(self, observation, rng=None):
        state = torch.as_tensor(observation, dtype=torch.float32, device=device).unsqueeze(0)
        action, _ = self.actor(state, rng)
        return action.squeeze(0).cpu().numpy()

    def update(self, batch, rng, execution):
        states, actions, rewards, next_states, terminal = batch
        alpha = self.log_alpha.detach().exp()
        with torch.no_grad():
            next_action, next_log_prob = self.actor(next_states, rng)
            next_q = torch.minimum(*self.targets(next_states, next_action))
            target = rewards + self.gamma * (1 - terminal) * (next_q - alpha * next_log_prob)

        first, second = self.critics(states, actions)
        self.critic_optimizer.zero_grad()
        (nn.functional.mse_loss(first, target) + nn.functional.mse_loss(second, target)).backward()
        execution.check()
        self.critic_optimizer.step()
        execution.optimizer_step("critic")  # One joint Adam call updates both critics.

        self.critics.requires_grad_(False)
        try:
            new_action, log_prob = self.actor(states, rng)
            q = torch.minimum(*self.critics(states, new_action))
            self.actor_optimizer.zero_grad()
            (alpha * log_prob - q).mean().backward()
            execution.check()
            self.actor_optimizer.step()
            execution.optimizer_step("actor")
        finally:
            self.critics.requires_grad_(True)

        self.alpha_optimizer.zero_grad()
        # The entropy target is minus the continuous action dimension.
        alpha_loss = -(self.log_alpha * (log_prob.detach() - 4)).mean()
        alpha_loss.backward()
        execution.check()
        self.alpha_optimizer.step()
        execution.optimizer_step("temperature")

        with torch.no_grad():
            for target_param, param in zip(self.targets.parameters(), self.critics.parameters()):
                target_param.lerp_(param, self.tau)


def walker_checkpoint(agent, settings, role, step, execution, checkpoints, *, resume_phase="online_training"):
    checkpoint = {"role": role, "step": step, "returns": [], "lengths": [], "transitions": 0,
                  "status": "incomplete"}
    checkpoints.append(checkpoint)
    started = perf_counter()
    env = None
    try:
        execution.start_phase("walker_evaluation")
        env = make_walker(settings["action_scale"])
        if role not in ("nominal", "nominal_midpoint", "pretrained_nominal"):
            env.shift()
        for seed in settings["eval_seeds"]:
            obs, _ = env.reset(seed=seed)
            total = 0.0
            start_step = checkpoint["transitions"]
            while True:
                execution.check()
                obs, reward, terminated, truncated, _ = env.step(agent.action(obs))
                total += float(reward)
                checkpoint["transitions"] += 1
                if terminated or truncated:
                    checkpoint["returns"].append(total)
                    checkpoint["lengths"].append(checkpoint["transitions"] - start_step)
                    break
        checkpoint["status"] = "completed"
    finally:
        if env is not None:
            env.close()
        checkpoint["seconds"] = perf_counter() - started
        execution.phase = resume_phase


def walker_outcome(checkpoints, settings, complete):
    valid = [entry for entry in checkpoints if entry["status"] == "completed"]
    baseline = next((mean(c["returns"]) for c in valid if c["role"] == "nominal"), None)
    immediate = next((mean(c["returns"]) for c in valid if c["role"] == "immediate_shifted"), None)
    threshold = None if baseline is None else baseline - max(10, 0.1 * abs(baseline))
    result = {
        "nominal_mean": baseline, "immediate_shifted_mean": immediate, "threshold": threshold,
        "meaningful_nominal": None if baseline is None else baseline >= settings["meaningful_return"],
        "status": "incomplete" if not complete else "not_recovered_within_budget",
        "recovery_transitions": None,
    }
    if immediate is None:
        return result
    if immediate >= threshold:
        result["status"] = "not_observably_degraded"
        return result
    streak = 0
    for checkpoint in valid:
        if checkpoint["role"] == "post_shift":
            streak = streak + 1 if mean(checkpoint["returns"]) >= threshold else 0
            if streak == 2:
                result.update(status="recovered", recovery_transitions=checkpoint["step"] - settings["shift_step"])
                break
    return result


def walker_post_checkpoints(settings):
    return [*range(settings["shift_step"] + settings["eval_interval"], settings["steps"],
                   settings["eval_interval"]), settings["steps"]]


def validate_walker_settings(settings):
    if not (0 < settings["batch_size"] <= settings["warmup"] < settings["shift_step"] < settings["steps"]
            and 0 < settings["eval_interval"] < settings["steps"] - settings["shift_step"]
            and settings["eval_seeds"]):
        raise ValueError("PoC 4 needs warmup < shift < budget and at least two post-shift checkpoints")


def run_poc4_bipedalwalker(settings=None, *, change_aware=False, run_index=1, execution=None, evidence=None):
    """Run one arm. The recorded budget counts only returned training transitions."""
    settings = WALKER_DEFAULTS if settings is None else settings
    validate_walker_settings(settings)
    execution = execution or AttemptExecution(
        training_timing_mode="cpu_wall" if device.type == "cpu" else "cuda_unavailable"
    )
    evidence = {} if evidence is None else evidence
    seed = 100 + run_index
    streams = {name: derive_seed(seed, WALKER_SCHEMA, name) % (2**63) for name in (
        "environment", "warmup", "exploration", "replay", "sac_update", "scheduler"
    )}
    evidence.update(training_seed=seed, seeds=streams, fingerprints={}, checkpoints=[],
                    calibration=None, shift_step=None, pre_shift_triggers=0,
                    eligible_pre_shift=0, first_post_shift_trigger=None, sac_cycles=0,
                    episode_endings={"terminated": 0, "truncated": 0})
    env = make_walker(settings["action_scale"])
    try:
        agent = WalkerSAC(settings, evidence["fingerprints"])
        replay = WalkerReplay(min(settings["steps"], 100000))
        warmup_rng = np.random.default_rng(streams["warmup"])
        replay_rng = np.random.default_rng(streams["replay"])
        explore = torch.Generator(device=device).manual_seed(streams["exploration"])
        update = torch.Generator(device=device).manual_seed(streams["sac_update"])
        scheduler = random.Random(streams["scheduler"])
        if change_aware:
            predictor, reference = initial_model(WalkerPredictor, 24, settings["width"], 46)
            predictor_optimizer = optim.Adam(predictor.parameters(), lr=settings["lr"])
            verify_initial_model(evidence["fingerprints"], "predictor", predictor, reference, 46,
                                 predictor_optimizer)

        residuals = []
        warmup = settings["warmup"]
        fit_steps = 3 * warmup // 4
        warmup_digest = hashlib.sha256()
        post_checks = set(walker_post_checkpoints(settings))
        observation, _ = env.reset(seed=streams["environment"])
        execution.start_phase("online_training")
        started = perf_counter()
        inference_seconds = predictor_seconds = 0.0
        timed = device.type == "cpu" and execution.training_timing_enabled
        try:
            for step in range(1, settings["steps"] + 1):
                execution.check()
                command = (
                    warmup_rng.uniform(-1, 1, size=4).astype(np.float32)
                    if step <= warmup else agent.action(observation, explore)
                )
                next_observation, reward, terminated, truncated, _ = env.step(command)
                done = terminated or truncated
                if done:
                    ending = "terminated" if terminated else "truncated"
                    evidence["episode_endings"][ending] += 1
                execution.transition(reward, done, shifted=env.scale != 1.0)
                replay.append(observation, command, reward, next_observation, terminated)
                if step <= warmup:
                    for values in (observation, command, next_observation, [reward, terminated, truncated]):
                        warmup_digest.update(np.asarray(values, dtype="<f4").tobytes())
                    if step == warmup:
                        evidence["warmup_sha256"] = warmup_digest.hexdigest()

                cycles = int(step > warmup)
                if change_aware:
                    state = torch.as_tensor(observation, dtype=torch.float32, device=device).unsqueeze(0)
                    action = torch.as_tensor(command, dtype=torch.float32, device=device).unsqueeze(0)
                    delta = torch.as_tensor(next_observation - observation, dtype=torch.float32, device=device)
                    # Fit on early nominal data; hold the predictor fixed while gathering
                    # residuals for scale and threshold calibration. Never recalibrate online.
                    if step > fit_steps:
                        tick = perf_counter() if timed else None
                        with torch.no_grad():
                            residual = predictor(state, action).squeeze(0) - delta
                            if step > warmup:
                                trigger = float((residual / scales).square().mean().item()) > threshold
                            else:
                                residuals.append(residual.cpu().numpy())
                        if tick is not None:
                            inference_seconds += perf_counter() - tick
                        if step == warmup:
                            held_out = np.asarray(residuals)
                            mean_squared = np.mean(held_out ** 2, axis=0)
                            scale = np.maximum(np.sqrt(mean_squared), settings["scale_floor"])
                            errors = np.mean((held_out / scale) ** 2, axis=1)
                            threshold = float(np.quantile(errors.astype(np.float64), settings["detector_quantile"]))
                            scales = torch.as_tensor(scale, dtype=torch.float32, device=device)
                            evidence["calibration"] = {
                                "fit_transitions": fit_steps, "held_out_transitions": len(held_out),
                                "scales": scale.tolist(), "mean_squared_residuals": mean_squared.tolist(),
                                "scores": errors.tolist(), "threshold": threshold,
                                "quantile": settings["detector_quantile"], "scale_floor": settings["scale_floor"],
                                "method": "nominal warmup, held-out residual RMS then score quantile",
                            }
                        elif step > warmup:
                            cycles = 2 if trigger else int(scheduler.random() < 0.25)
                            if step <= settings["shift_step"]:
                                evidence["eligible_pre_shift"] += 1
                                evidence["pre_shift_triggers"] += int(trigger)
                            elif trigger and evidence["first_post_shift_trigger"] is None:
                                evidence["first_post_shift_trigger"] = step
                    if step <= fit_steps or step > warmup:
                        tick = perf_counter() if timed else None
                        predictor_optimizer.zero_grad()
                        nn.functional.mse_loss(predictor(state, action).squeeze(0), delta).backward()
                        execution.check()
                        predictor_optimizer.step()
                        if tick is not None:
                            predictor_seconds += perf_counter() - tick
                        execution.optimizer_step("predictor")

                for _ in range(cycles):
                    agent.update(replay.sample(settings["batch_size"], replay_rng), update, execution)
                    evidence["sac_cycles"] += 1

                if step == settings["shift_step"]:
                    walker_checkpoint(agent, settings, "nominal", step, execution, evidence["checkpoints"])
                    walker_checkpoint(agent, settings, "immediate_shifted", step, execution, evidence["checkpoints"])
                    env.shift()
                    evidence["shift_step"] = step
                elif step in post_checks:
                    walker_checkpoint(agent, settings, "post_shift", step, execution, evidence["checkpoints"])

                if step < settings["steps"]:
                    observation = env.reset()[0] if done else next_observation
        finally:
            evaluation_seconds = sum(c.get("seconds", 0.0) for c in evidence["checkpoints"])
            evidence.update(
                evaluation_seconds=evaluation_seconds,
                training_seconds=perf_counter() - started - evaluation_seconds if timed else None,
                predictor_inference_seconds=inference_seconds if timed and change_aware else None,
                predictor_training_seconds=predictor_seconds if timed and change_aware else None,
            )
        return evidence
    finally:
        env.close()


# Validate change-aware policy updates to reduce computation while boosting adaptation capabilities

#------------------------------------------------------------------------------------
# BipedalWalker offline data and SAC pretraining (shared by PoCs 5 and 6)

WALKER_DATA_SCHEMA = "bipedalwalker-nominal-data-v1"
WALKER_OFFLINE_SCHEMA = "bipedalwalker-offline-v1"
WALKER_HYBRID_SCHEMA = "bipedalwalker-hybrid-v1"
WALKER_SCHEMAS = {4: WALKER_SCHEMA, 5: WALKER_OFFLINE_SCHEMA, 6: WALKER_HYBRID_SCHEMA}
WALKER_BATCH_APPROACHES = {4: WALKER_APPROACHES, 5: ("offline",), 6: ("hybrid",)}
WALKER_OFFLINE_KEYS = ("width", "batch_size", "lr", "gamma", "tau", "action_scale", "eval_seeds",
                       "offline_updates")
WALKER_HYBRID_CAPACITY = 100000
WALKER_PRETRAIN_SCHEMA = "bipedalwalker-pretrain-v1"
WALKER_DATA_POLICIES = ("heuristic", "perturbed_heuristic", "uniform_random")
WALKER_QUALITY_SEEDS = (2901, 2902, 2903, 2904, 2905)


def walker_dataset_path(project_dir, count=50000):
    return project_dir / "datasets" / "bipedalwalker" / f"nominal-mixture-v1-{count}.npz"


def check_walker_heuristic(execution):
    # Use the installed Gymnasium controller directly. No training or copied
    # controller implementation is needed to obtain the demonstrations.
    from gymnasium.envs.box2d.bipedal_walker import BipedalWalkerHeuristics

    env = make_walker(0.7)
    outcomes = []
    try:
        for seed in WALKER_QUALITY_SEEDS:
            controller = BipedalWalkerHeuristics()
            state, _ = env.reset(seed=seed)
            total, length = 0.0, 0
            while True:
                execution.check()
                state, reward, terminated, truncated, _ = env.step(controller.step_heuristic(state))
                total += float(reward)
                length += 1
                if terminated or truncated:
                    break
            outcome = {"seed": seed, "return": total, "length": length,
                       "terminated": bool(terminated), "truncated": bool(truncated)}
            outcomes.append(outcome)
            print(f"Heuristic check seed {seed}: return={total:.2f}, length={length}, "
                  f"terminated={terminated}, truncated={truncated}")
    finally:
        env.close()
    if sum(row["return"] >= 100 for row in outcomes) < 2 or max(row["return"] for row in outcomes) < 200:
        raise ValueError("Heuristic quality check failed: expected two returns >=100 and one >=200; "
                         "the offline dataset was not collected")
    return outcomes


def walker_dataset_digest(manifest, arrays):
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256((canonical + fingerprint_arrays(arrays)).encode()).hexdigest()


def collect_walker_dataset(path, count, timeout_seconds=None):
    """Collect exact transition quotas in nominal physics and publish the verified file once."""
    from gymnasium.envs.box2d.bipedal_walker import BipedalWalkerHeuristics

    if count < 10 or count % 10:
        raise ValueError("Dataset transition count must be a positive multiple of ten")
    if path.exists():
        raise FileExistsError(f"Dataset already exists: {path}")
    execution = AttemptExecution(timeout_seconds)
    execution.start_phase("walker_heuristic_check")
    quality = check_walker_heuristic(execution)
    execution.start_phase("walker_dataset_collection")
    quotas = dict(zip(WALKER_DATA_POLICIES, (6 * count // 10, 3 * count // 10, count // 10)))
    seeds = {"terrain_first": 3001, "perturbation": 4001, "uniform_random": 4002}
    perturb = np.random.default_rng(seeds["perturbation"])
    uniform = np.random.default_rng(seeds["uniform_random"])
    arrays = {
        "observations": np.empty((count, 24), dtype="<f4"),
        "actions": np.empty((count, 4), dtype="<f4"),
        "rewards": np.empty(count, dtype="<f8"),
        "next_observations": np.empty((count, 24), dtype="<f4"),
        "terminated": np.empty(count, dtype=np.bool_),
        "truncated": np.empty(count, dtype=np.bool_),
    }
    rollouts = []
    offset = 0
    started = perf_counter()
    env = make_walker(0.7)
    try:
        for policy, quota in quotas.items():
            limit = offset + quota
            while offset < limit:
                execution.check()
                terrain_seed = seeds["terrain_first"] + len(rollouts)
                observation, _ = env.reset(seed=terrain_seed)
                controller = BipedalWalkerHeuristics()
                first, total = offset, 0.0
                while offset < limit:
                    execution.check()
                    if policy == "uniform_random":
                        command = uniform.uniform(-1, 1, 4)
                    else:
                        command = controller.step_heuristic(observation)
                        if policy == "perturbed_heuristic":
                            command = np.clip(command + perturb.normal(0, 0.05, 4), -1, 1)
                    command = np.asarray(command, dtype=np.float32)
                    next_observation, reward, terminated, truncated, _ = env.step(command)
                    for key, value in zip(arrays, (
                        observation, command, reward, next_observation, terminated, truncated
                    )):
                        arrays[key][offset] = value
                    offset += 1
                    total += float(reward)
                    observation = next_observation
                    if terminated or truncated:
                        break
                rollouts.append({"policy": policy, "seed": terrain_seed, "length": offset - first,
                                 "return": total, "terminated": bool(terminated), "truncated": bool(truncated),
                                 "quota_cutoff": not (terminated or truncated)})
    finally:
        env.close()

    manifest = {
        "schema": WALKER_DATA_SCHEMA, "environment_id": "BipedalWalker-v3", "hardcore": False,
        "action_scale": 1.0, "perturbation_std": 0.05, "collector": "Gymnasium BipedalWalkerHeuristics",
        "packages": {"gymnasium": gym.__version__, "numpy": np.__version__, "box2d-py": version("box2d-py")},
        "seeds": seeds, "transition_count": count, "mixture": quotas, "rollouts": rollouts,
        "heuristic_quality": quality, "collection_seconds": perf_counter() - started,
    }
    manifest["content_sha256"] = walker_dataset_digest(manifest, arrays)
    payload = BytesIO()
    np.savez_compressed(payload, metadata=json.dumps(manifest, allow_nan=False), **arrays)
    encoded = payload.getvalue()
    read_walker_dataset(encoded)
    execution.finish()
    path.parent.mkdir(parents=True, exist_ok=True)
    publish_result_file(path, encoded)
    print(f"Saved {count:,} nominal transitions to {path}")
    print(f"Transitions by policy: {quotas}; SHA-256: {hashlib.sha256(encoded).hexdigest()}")
    return manifest


def read_walker_dataset(encoded):
    with np.load(BytesIO(encoded), allow_pickle=False) as source:
        keys = ("observations", "actions", "rewards", "next_observations", "terminated", "truncated")
        if set(source.files) != {"metadata", *keys}:
            raise ValueError("Unexpected Walker dataset fields")
        saved = json.loads(source["metadata"].item())
        arrays = {key: source[key] for key in keys}

    manifest = {key: value for key, value in saved.items() if key != "content_sha256"}
    if (manifest["schema"] != WALKER_DATA_SCHEMA or manifest["environment_id"] != "BipedalWalker-v3"
            or manifest["hardcore"] is not False or manifest["action_scale"] != 1.0
            or manifest["collector"] != "Gymnasium BipedalWalkerHeuristics"
            or manifest["seeds"] != {"terrain_first": 3001, "perturbation": 4001, "uniform_random": 4002}
            or manifest["perturbation_std"] != 0.05 or not math.isfinite(manifest["collection_seconds"])
            or manifest["collection_seconds"] < 0):
        raise ValueError("Invalid Walker dataset protocol")
    count = manifest["transition_count"]
    if type(count) is not int or count < 10 or count % 10:
        raise ValueError("Invalid Walker transition count")
    shape_and_type = (((count, 24), "<f4"), ((count, 4), "<f4"), ((count,), "<f8"),
                      ((count, 24), "<f4"), ((count,), "?"), ((count,), "?"))
    for (key, values), (shape, dtype) in zip(arrays.items(), shape_and_type):
        if values.shape != shape or values.dtype != np.dtype(dtype) or not np.isfinite(values).all():
            raise ValueError(f"Invalid Walker dataset array: {key}")
    if np.any(np.abs(arrays["actions"]) > 1) or saved["content_sha256"] != walker_dataset_digest(manifest, arrays):
        raise ValueError("Walker action bounds or content checksum mismatch")

    quotas = dict(zip(WALKER_DATA_POLICIES, (6 * count // 10, 3 * count // 10, count // 10)))
    quality = manifest["heuristic_quality"]
    if ([row["seed"] for row in quality] != list(WALKER_QUALITY_SEEDS)
            or any(not math.isfinite(row["return"]) or row["length"] < 1
                   or not (row["terminated"] or row["truncated"]) for row in quality)
            or sum(row["return"] >= 100 for row in quality) < 2
            or max(row["return"] for row in quality) < 200):
        raise ValueError("Walker heuristic quality evidence mismatch")
    counts = dict.fromkeys(WALKER_DATA_POLICIES, 0)
    offset = 0
    for index, row in enumerate(manifest["rollouts"]):
        length = row["length"]
        policy = row["policy"]
        if (type(length) is not int or length <= 0 or offset + length > count or policy not in counts
                or row["seed"] != manifest["seeds"]["terrain_first"] + index):
            raise ValueError("Invalid Walker rollout boundary")
        end = offset + length
        terminated, truncated = arrays["terminated"][offset:end], arrays["truncated"][offset:end]
        if (np.any(terminated[:-1] | truncated[:-1])
                or row["terminated"] is not bool(terminated[-1]) or row["truncated"] is not bool(truncated[-1])
                or row["quota_cutoff"] is not (not (terminated[-1] or truncated[-1]))
                or (row["quota_cutoff"] and counts[policy] + length != quotas[policy])
                or not np.array_equal(arrays["observations"][offset + 1:end],
                                      arrays["next_observations"][offset:end - 1])
                or not math.isclose(row["return"], float(arrays["rewards"][offset:end].sum()),
                                    rel_tol=1e-10, abs_tol=1e-10)):
            raise ValueError("Walker rollout return or end flags mismatch")
        counts[policy] += length
        offset = end
    if count >= 50000 and not any(row["policy"] == "heuristic" and not row["quota_cutoff"]
                                  and row["return"] >= 200 for row in manifest["rollouts"]):
        raise ValueError("Collected full mixture contains no complete heuristic rollout reaching +200")
    if offset != count or counts != quotas or counts != manifest["mixture"]:
        raise ValueError("Walker transition mixture mismatch")
    return saved, arrays


def load_walker_offline_replay(path, capacity=None):
    encoded = path.read_bytes()
    manifest, arrays = read_walker_dataset(encoded)
    count = manifest["transition_count"]
    replay = WalkerReplay(count if capacity is None else capacity)
    if len(replay.reward) < count:
        raise ValueError("Replay capacity cannot hold the saved dataset")
    replay.observation[:count] = arrays["observations"]
    replay.command[:count] = arrays["actions"]
    replay.reward[:count, 0] = arrays["rewards"]
    replay.next_observation[:count] = arrays["next_observations"]
    # Preserve both flags in the artifact; only real termination masks bootstrapping.
    replay.terminal[:count, 0] = arrays["terminated"]
    replay.size = count
    # A larger hybrid buffer fills its empty slots before replacing old data.
    replay.position = count % len(replay.reward)
    return replay, walker_dataset_provenance(path, encoded, manifest)


def walker_dataset_provenance(path, encoded, manifest):
    return {"path": str(path.resolve()), "file_sha256": hashlib.sha256(encoded).hexdigest(),
            **{key: manifest[key] for key in ("content_sha256", "transition_count", "mixture", "packages", "seeds")}}


def pretrain_walker_sac(settings, replay, run_index, execution, evidence):
    """Shared fixed-data pretraining; the loop has no environment object or live steps."""
    if replay.size < settings["batch_size"]:
        raise ValueError("Saved dataset is smaller than the SAC minibatch")
    root_seed = 100 + run_index
    seeds = {name: derive_seed(root_seed, WALKER_PRETRAIN_SCHEMA, name) % (2**63)
             for name in ("replay", "sac_update")}
    evidence.update(training_seed=root_seed, seeds=seeds, fingerprints={}, sac_cycles=0)
    agent = WalkerSAC(settings, evidence["fingerprints"])
    replay_rng = np.random.default_rng(seeds["replay"])
    update_rng = torch.Generator(device=device).manual_seed(seeds["sac_update"])
    execution.start_phase("offline_training")
    execution.counters()
    started = perf_counter()
    try:
        for _ in range(settings["offline_updates"]):
            execution.check()
            agent.update(replay.sample(settings["batch_size"], replay_rng), update_rng, execution)
            evidence["sac_cycles"] += 1
    finally:
        evidence["training_seconds"] = (
            perf_counter() - started if execution.training_timing_enabled and device.type == "cpu" else None
        )
    return agent


def walker_pretraining_state(agent):
    return {
        "actor": agent.actor.state_dict(), "critics": agent.critics.state_dict(),
        "targets": agent.targets.state_dict(), "log_alpha": agent.log_alpha.detach(),
        "actor_optimizer": agent.actor_optimizer.state_dict(),
        "critic_optimizer": agent.critic_optimizer.state_dict(),
        "alpha_optimizer": agent.alpha_optimizer.state_dict(),
    }


# PoC 5 - BipedalWalker offline SAC
def run_poc5_bipedalwalker(settings, *, run_index=1, execution=None, evidence=None, checkpoint_path=None):
    execution = execution or AttemptExecution(
        training_timing_mode="cpu_wall" if device.type == "cpu" else "cuda_unavailable"
    )
    evidence = {} if evidence is None else evidence
    evidence["checkpoints"] = []
    execution.start_phase("offline_dataset_load")
    replay, evidence["dataset"] = load_walker_offline_replay(Path(settings["dataset_path"]))
    agent = pretrain_walker_sac(settings, replay, run_index, execution, evidence)
    evidence["pretraining"] = save_walker_boundary(agent, evidence["sac_cycles"], execution, checkpoint_path)
    for role in ("nominal", "shifted"):
        walker_checkpoint(agent, settings, role, 0, execution, evidence["checkpoints"],
                          resume_phase="walker_evaluation")
    return evidence


def save_walker_boundary(agent, cycles, execution, checkpoint_path):
    execution.start_phase("pretraining_boundary")
    state = walker_pretraining_state(agent)
    boundary = {
        "schema": WALKER_PRETRAIN_SCHEMA, "cycles": cycles,
        "alpha": float(agent.log_alpha.detach().exp().item()),
        "model_sha256": {name: model_fingerprint(getattr(agent, name))
                         for name in ("actor", "critics", "targets")},
    }
    if checkpoint_path is not None:
        payload = BytesIO()
        torch.save(state, payload)
        encoded = payload.getvalue()
        boundary.update(file=checkpoint_path.name, file_sha256=hashlib.sha256(encoded).hexdigest())
        execution.check()
        publish_result_file(checkpoint_path, encoded)
    return boundary


#------------------------------------------------------------------------------------
# PoC 6 - BipedalWalker hybrid offline-online SAC

def validate_walker_hybrid_budget(settings):
    if not (0 < settings["shift_step"] < settings["steps"]
            and 0 < settings["eval_interval"] < settings["steps"] - settings["shift_step"]):
        raise ValueError("PoC 6 needs a shift inside the online budget and at least two post-shift checkpoints")


def walker_hybrid_checkpoints(settings):
    shift = settings["shift_step"]
    # The midpoint becomes 100,000 under the planning budget. Very small
    # smoke configurations may have no separate midpoint before the shift.
    nominal = [("nominal_midpoint", shift // 2)] if shift > 1 else []
    return [("pretrained_nominal", 0), ("pretrained_shifted", 0), *nominal,
            ("nominal", shift), ("immediate_shifted", shift),
            *(("post_shift", step) for step in walker_post_checkpoints(settings))]


def walker_hybrid_seeds(run_index):
    return {name: derive_seed(100 + run_index, WALKER_HYBRID_SCHEMA, name) % (2**63)
            for name in ("environment", "exploration", "replay", "sac_update")}


def restore_walker_pretraining(folder, settings, run_index, evidence):
    # The JSON record provides the experimental context that bare weights lack.
    source = json.loads((folder / f"run_{run_index:03d}_offline.json").read_text(encoding="utf-8"))
    manifest = json.loads((folder / "batch.json").read_text(encoding="utf-8"))
    if (source["status"] != "completed" or source["export_status"] != "saved"
            or source["run_index"] != run_index or source["batch_id"] != manifest["batch_id"]
            or manifest["poc"] != 5 or manifest["schema"] != WALKER_OFFLINE_SCHEMA
            or not 1 <= run_index <= manifest["requested_runs"]
            or source["configuration"] != manifest["configuration"]
            or source["protocol_version"] != WALKER_OFFLINE_SCHEMA
            or source["execution_environment"] != execution_environment()
            or any(source["configuration"][key] != settings[key] for key in WALKER_OFFLINE_KEYS)):
        raise ValueError("PoC 5 checkpoint settings, run index or execution environment are incompatible")
    for key, value in evidence["dataset"].items():
        # The same artifact may be mounted at a different path.
        if key != "path" and source["walker"]["dataset"][key] != value:
            raise ValueError(f"PoC 5 checkpoint dataset mismatch: {key}")
    state = validate_walker_offline_record(source, folder)
    offline = evidence["offline"]
    agent = WalkerSAC(settings, offline.setdefault("fingerprints", {}))
    if offline["fingerprints"] != source["walker"]["fingerprints"]:
        raise ValueError("PoC 5 checkpoint initialisation does not match the local reference")
    for name in ("actor", "critics", "targets"):
        model = getattr(agent, name)
        if any(state[name][key].dtype != tensor.dtype or not torch.isfinite(state[name][key]).all()
               for key, tensor in model.state_dict().items()):
            raise ValueError(f"PoC 5 checkpoint tensor type or finiteness mismatch: {name}")
        model.load_state_dict(state[name], strict=True)
    if state["log_alpha"].shape != agent.log_alpha.shape or state["log_alpha"].dtype != agent.log_alpha.dtype:
        raise ValueError("PoC 5 checkpoint temperature tensor mismatch")
    with torch.no_grad():
        agent.log_alpha.copy_(state["log_alpha"])
    for name, optimizer in (("actor_optimizer", agent.actor_optimizer),
                            ("critic_optimizer", agent.critic_optimizer),
                            ("alpha_optimizer", agent.alpha_optimizer)):
        saved = state[name]
        expected = optimizer.state_dict()["param_groups"]
        if saved["param_groups"] != expected:
            raise ValueError(f"PoC 5 checkpoint optimiser settings mismatch: {name}")
        # Adam moments must fit the same parameters before the online step.
        parameters = [parameter for group in optimizer.param_groups for parameter in group["params"]]
        for index, parameter in enumerate(parameters):
            for moment in ("exp_avg", "exp_avg_sq"):
                tensor = saved["state"][index][moment]
                if tensor.shape != parameter.shape or tensor.dtype != parameter.dtype or not torch.isfinite(tensor).all():
                    raise ValueError(f"PoC 5 checkpoint optimiser moment mismatch: {name}")
        optimizer.load_state_dict(saved)
    offline.update(sac_cycles=source["walker"]["sac_cycles"], seeds=source["walker"]["seeds"],
                   training_seed=source["walker"]["training_seed"], training_seconds=None,
                   inherited_training_seconds=source["walker"]["training_seconds"],
                   inherited_steps=source["attempt_execution"]["progress_by_phase"]["offline_training"]["optimizer_updates"],
                   source_checkpoint=source["walker"]["pretraining"],
                   source_state_sha256=walker_learning_fingerprint(state))
    return agent


def walker_learning_fingerprint(saved_state):
    # Include Adam moments and step counters as well as model parameters. This
    # makes a matched continuation test stronger than a reward-only comparison.
    tensors = {}
    for name, value in saved_state.items():
        if name.endswith("_optimizer"):
            for index, state in value["state"].items():
                for key, tensor in state.items():
                    tensors[f"{name}.{index}.{key}"] = tensor.detach().cpu().numpy()
        elif name == "log_alpha":
            tensors[name] = value.cpu().numpy()
        else:
            for key, tensor in value.items():
                tensors[f"{name}.{key}"] = tensor.detach().cpu().numpy()
    return fingerprint_arrays(tensors)


def run_poc6_bipedalwalker(settings, *, run_index=1, execution=None, evidence=None, checkpoint_path=None):
    execution = execution or AttemptExecution(
        training_timing_mode="cpu_wall" if device.type == "cpu" else "cuda_unavailable"
    )
    evidence = {} if evidence is None else evidence
    checkpoints = []
    offline = {"mode": "restored" if settings["pretraining_batch"] else "fresh"}
    online = {"sac_cycles": 0, "replay_insertions": 0, "shift_step": None,
              "first_scaled_transition": None, "seeds": walker_hybrid_seeds(run_index)}
    evidence.update(checkpoints=checkpoints, offline=offline, online=online)
    execution.start_phase("offline_dataset_load")
    replay, evidence["dataset"] = load_walker_offline_replay(Path(settings["dataset_path"]), WALKER_HYBRID_CAPACITY)
    if evidence["dataset"]["transition_count"] != 50000:
        raise ValueError("PoC 6 requires the verified 50,000-transition PoC 5 dataset")
    if settings["pretraining_batch"]:
        execution.start_phase("checkpoint_load")
        started = perf_counter()
        try:
            agent = restore_walker_pretraining(Path(settings["pretraining_batch"]), settings, run_index, evidence)
        finally:
            offline["checkpoint_load_seconds"] = perf_counter() - started
    else:
        agent = pretrain_walker_sac(settings, replay, run_index, execution, offline)
    offline["boundary"] = save_walker_boundary(agent, offline["sac_cycles"], execution, checkpoint_path)
    offline["state_sha256"] = walker_learning_fingerprint(walker_pretraining_state(agent))

    schedule = walker_hybrid_checkpoints(settings)
    for role, step in schedule[:2]:
        walker_checkpoint(agent, settings, role, step, execution, checkpoints, resume_phase="walker_evaluation")
    online_checks = {}
    for role, step in schedule[2:]:
        online_checks.setdefault(step, []).append(role)

    # Both restored and freshly pretrained agents start these streams from
    # the same seeds. Evaluation uses deterministic actions in separate envs.
    seeds = online["seeds"]
    replay_rng = np.random.default_rng(seeds["replay"])
    explore = torch.Generator(device=device).manual_seed(seeds["exploration"])
    update = torch.Generator(device=device).manual_seed(seeds["sac_update"])
    execution.start_phase("online_setup")
    env = make_walker(settings["action_scale"])
    evaluation_start = len(checkpoints)
    try:
        execution.start_phase("online_training")
        execution.counters()
        started = perf_counter()
        try:
            observation, _ = env.reset(seed=seeds["environment"])
            for step in range(1, settings["steps"] + 1):
                execution.check()
                command = agent.action(observation, explore)
                following, reward, terminated, truncated, _ = env.step(command)
                if env.scale != 1.0 and online["first_scaled_transition"] is None:
                    online["first_scaled_transition"] = step
                # Keep the original command and mask bootstrapping only for true termination.
                replay.append(observation, command, reward, following, terminated)
                online["replay_insertions"] += 1
                done = terminated or truncated
                mixed = (done and env.scale != 1.0
                         and execution.counters()["partial_episode_transitions"] >= step - settings["shift_step"])
                execution.transition(reward, done, shifted=env.scale != 1.0, mixed=mixed)
                agent.update(replay.sample(settings["batch_size"], replay_rng), update, execution)
                online["sac_cycles"] += 1
                for role in online_checks.get(step, ()):
                    walker_checkpoint(agent, settings, role, step, execution, checkpoints)
                if step == settings["shift_step"]:
                    env.shift()
                    online["shift_step"] = step
                # The shift itself does not reset or terminate an episode.
                if step < settings["steps"]:
                    observation = env.reset()[0] if done else following
        finally:
            evaluation_seconds = sum(c.get("seconds", 0) for c in checkpoints[evaluation_start:])
            online["training_seconds"] = (
                perf_counter() - started - evaluation_seconds if execution.training_timing_enabled else None
            )
            online["resident_offline"] = max(0, min(50000, WALKER_HYBRID_CAPACITY - online["replay_insertions"]))
            online["resident_online"] = replay.size - online["resident_offline"]
    finally:
        env.close()
    execution.start_phase("online_boundary")
    online["state_sha256"] = walker_learning_fingerprint(walker_pretraining_state(agent))
    return evidence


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

    validate_reward_metrics(record)
    metrics = record["metrics"]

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


def validate_reward_metrics(record):
    """Verify the reward and update fields shared by historical result formats."""
    poc = record["poc"]
    config = record["configuration"]
    metrics = record["metrics"]
    json.dumps(metrics, allow_nan=False)
    if type(metrics["policy_updates"]) is not int or metrics["policy_updates"] < 0:
        raise ValueError("Invalid DQN update count")
    if poc == 1:
        episode_budget = None if config.get("transition_budget") is not None else config["episodes"]
        reward_checks = (("training_rewards", "last_10_training_average", episode_budget),)
    else:
        reward_checks = (
            ("stable_rewards", "stable_average", config["evaluation_episodes"]),
            ("shifted_rewards", "shifted_average", config["evaluation_episodes"]),
        )
        if poc == 3:
            reward_checks += (("training_rewards", None, config["online_episodes"]),)
    for rewards_key, average_key, length in reward_checks:
        rewards = metrics[rewards_key]
        if (not isinstance(rewards, list) or (length is not None and len(rewards) != length)
                or any(type(reward) not in (int, float) or not np.isfinite(reward) for reward in rewards)):
            raise ValueError(f"Invalid recorded episodes for {rewards_key}")
        if average_key is not None:
            samples = rewards[-10:] if poc == 1 else rewards
            average = metrics[average_key]
            if (not samples or type(average) not in (int, float)
                    or not np.isclose(mean(samples), average, rtol=1e-12, atol=1e-12)):
                raise ValueError(f"Inconsistent {average_key}")



# Raw counts and episode rows live in attempt_execution.progress_by_phase.
INTERACTION_PHASES = ("dataset_collection", "online_training", "nominal_evaluation", "shifted_evaluation")
TRAINING_PHASES = ("offline_training", "online_training")
POLICY_COUNTERS = ("scheduled_policy_updates", "attempted_policy_updates", "skipped_policy_updates")
MEASUREMENT_COLUMNS = (
    "dataset_transitions", "online_transitions", "evaluation_transitions", "total_transitions",
    "completed_episodes", *POLICY_COUNTERS, "dqn_steps", "offline_dqn_steps", "online_dqn_steps",
    "predictor_steps", "cumulative_training_return", "online_dqn_steps_per_transition",
)


def measure_progress(progress, poc):
    """Derive per-attempt totals from the observed phase counters."""
    def transitions(phase):
        return progress.get(phase, {}).get("environment_transitions", 0)

    offline = progress.get("offline_training", {})
    online = progress.get("online_training", {})
    offline_steps = offline.get("optimizer_updates", {}).get("dqn", 0)
    online_steps = online.get("optimizer_updates", {}).get("dqn", 0)
    online_transitions = transitions("online_training")
    return {
        "dataset_transitions": transitions("dataset_collection"),
        "online_transitions": online_transitions,
        "evaluation_transitions": transitions("nominal_evaluation") + transitions("shifted_evaluation"),
        "total_transitions": sum(transitions(phase) for phase in INTERACTION_PHASES),
        "completed_episodes": sum(counts["completed_episodes"] for counts in progress.values()),
        **{name: sum(progress.get(phase, {}).get(name, 0) for phase in TRAINING_PHASES)
           for name in POLICY_COUNTERS},
        "dqn_steps": offline_steps + online_steps,
        "offline_dqn_steps": offline_steps,
        "online_dqn_steps": online_steps,
        "predictor_steps": online.get("optimizer_updates", {}).get("predictor", 0),
        "cumulative_training_return": (
            sum(episode["return"] for episode in online.get("episodes", [])) if poc != 2 else None
        ),
        "online_dqn_steps_per_transition": online_steps / online_transitions if online_transitions else None,
    }


def validate_measurements(record, progress, *, completed):
    """Reconcile phase counters, episode history, and derived measurements."""
    poc = record["poc"]
    aware = record["approach"] == "change_aware"
    config = record["configuration"]
    allowed = {
        1: ({"online_training", "nominal_evaluation", "shifted_evaluation"}
            if record["reproducibility"].get("poc1_adaptation") is not None else {"online_training"}),
        2: {"dataset_collection", "offline_training", "nominal_evaluation", "shifted_evaluation"},
        3: {*INTERACTION_PHASES, "offline_training"},
    }[poc]
    if not progress.keys() <= allowed:
        raise ValueError("Unexpected measurement phase")
    for phase, counts in progress.items():
        def count(name, value):
            if type(value) is not int or value < 0:
                raise ValueError(f"{phase}: invalid {name}")
            return value

        transitions = count("transitions", counts["environment_transitions"])
        partial = count("partial transitions", counts["partial_episode_transitions"])
        episodes = counts["episodes"]
        if count("episode count", counts["completed_episodes"]) != len(episodes):
            raise ValueError(f"{phase}: completed episode count differs from history")
        end = 0
        for index, episode in enumerate(episodes, 1):
            length = count("episode length", episode["length"])
            end += length
            shifted = phase == "shifted_evaluation" or (phase == "online_training" and index > 60)
            regime = "shifted" if shifted else "nominal"
            shift_step = config.get("shift_transition")
            if phase == "online_training" and shift_step is not None:
                regime = "nominal" if end <= shift_step else "shifted" if end - length >= shift_step else "mixed"
            if (length == 0 or episode["phase"] != phase or episode["episode_index"] != index
                    or episode["phase_transition_end"] != end
                    or episode["regime"] != regime
                    or type(episode["return"]) not in (int, float) or not math.isfinite(episode["return"])):
                raise ValueError(f"{phase}: invalid episode history at episode {index}")
        if end + partial != transitions or (phase not in INTERACTION_PHASES and transitions):
            raise ValueError(f"{phase}: episode lengths and partial progress do not match transitions")
        if counts["episode_rewards"] != [episode["return"] for episode in episodes]:
            raise ValueError(f"{phase}: episode returns disagree")
        partial_reward = counts["partial_episode_reward"]
        if (partial and (type(partial_reward) not in (int, float) or not math.isfinite(partial_reward))
                or not partial and partial_reward is not None):
            raise ValueError(f"{phase}: invalid partial episode return")
        cut_at_budget = phase == "online_training" and transitions == config.get("transition_budget")
        if completed and partial and phase != "dataset_collection" and not cut_at_budget:
            raise ValueError(f"{phase}: completed execution has an unfinished episode")

        scheduled, attempted, skipped = (count(name, counts[name]) for name in POLICY_COUNTERS)
        updates = counts["optimizer_updates"]
        if not updates.keys() <= {"dqn", "predictor"}:
            raise ValueError(f"{phase}: unknown optimizer counter")
        dqn = count("DQN steps", updates.get("dqn", 0))
        predictor = count("predictor steps", updates.get("predictor", 0))
        if (not skipped + dqn <= attempted <= scheduled
                or completed and skipped + dqn != attempted
                or completed and attempted != scheduled):
            raise ValueError(f"{phase}: scheduled, attempted, skipped and DQN steps disagree")
        if phase == "offline_training":
            # A completed offline protocol executes its entire update budget.
            budget = config["training_steps"] if poc == 2 else config["offline_training_steps"]
            if scheduled > budget or completed and scheduled != budget:
                raise ValueError("Offline schedule differs from the intended budget")
        elif phase == "online_training":
            # Online insertion happens before the update call. The PoC 1
            # warmup always schedules one call while filling the 64-item batch.
            starting_replay = 0 if poc == 1 else config["dataset_size"]
            warmup_skips = min(transitions, max(0, 63 - starting_replay))
            if skipped > warmup_skips or completed and skipped != warmup_skips:
                raise ValueError("Online replay warmup skips disagree with available transitions")
            warmup = min(transitions, 500)
            if aware:
                if scheduled > warmup + 2 * (transitions - warmup) or completed and scheduled < warmup:
                    raise ValueError("Change-aware schedule disagrees with training transitions")
            elif scheduled > transitions or completed and scheduled != transitions:
                raise ValueError("Fixed online schedule disagrees with training transitions")
        elif scheduled:
            raise ValueError(f"{phase}: DQN updates are not applicable")
        expected_predictor = transitions if phase == "online_training" and aware else 0
        if predictor > expected_predictor or completed and predictor != expected_predictor:
            raise ValueError(f"{phase}: predictor steps disagree with applicable transitions")

    expected = measure_progress(progress, poc)
    saved = record["measurements"]
    if not isinstance(saved, dict) or saved.keys() != expected.keys() or any(
        type(saved[key]) is not type(value) or saved[key] != value for key, value in expected.items()
    ):
        raise ValueError("Saved totals or normalised update frequency disagree with raw evidence")
    metrics = record.get("metrics")
    if completed and metrics is None:
        raise ValueError("Completed run is missing its reward and update summary")
    if metrics is not None:
        for phase, reward_key in (
            ("online_training", "training_rewards"), ("nominal_evaluation", "stable_rewards"),
            ("shifted_evaluation", "shifted_rewards"),
        ):
            if reward_key in metrics and metrics[reward_key] != progress.get(phase, {}).get("episode_rewards", []):
                raise ValueError(f"{phase}: reward summary differs from episode history")
        if metrics["policy_updates"] != expected["dqn_steps"]:
            raise ValueError("DQN update summary differs from phase counts")
    if completed and poc in (2, 3):
        evidence = record["reproducibility"]
        # A concurrent publisher can win after this attempt has collected its own data.
        collected = evidence["dataset"]["collection_seconds"] is not None
        if expected["dataset_transitions"] != (config["dataset_size"] if collected else 0):
            raise ValueError("Collection transitions disagree with dataset provenance")
        if expected["offline_dqn_steps"] != evidence["offline_checkpoint"]["executed_updates"]:
            raise ValueError("Offline DQN steps disagree with the pretraining checkpoint")


# Stage 3B wall intervals are not additive with their enclosing training segment.
# The same field contract is used to rederive measurements from saved evidence.
TIMING_COLUMNS = (
    "offline_training_seconds", "online_training_seconds", "training_seconds",
    "offline_dqn_seconds", "online_dqn_seconds", "mean_offline_dqn_step_seconds",
    "mean_online_dqn_step_seconds", "predictor_inference_seconds",
    "predictor_training_seconds", "mean_predictor_step_seconds",
    "online_seconds_per_transition", "predictor_wall_fraction",
)
TIMING_COMPONENTS = ("dqn", "predictor_inference", "predictor_training")
PAIR_COLUMNS = (
    "run_index", "training_seed", "online_dqn_step_reduction",
    "online_dqn_steps_per_transition_reduction", "training_seconds_reduction",
    "training_percent_reduction", "online_seconds_per_transition_reduction",
)


def applicable_training_phases(poc):
    return {1: ("online_training",), 2: ("offline_training",), 3: TRAINING_PHASES}[poc]


def timing_metrics(record):
    segments = record["training_timing"]["segments"]
    offline = segments.get("offline_training", {})
    online = segments.get("online_training", {})

    def complete_seconds(segment):
        if segment.get("status") == "complete":
            return (segment["end_offset_seconds"] - segment["start_offset_seconds"]
                    - segment.get("evaluation_seconds", 0.0))
        return None

    def component(segment, name, *, average=False):
        measured = segment.get("components", {}).get(name)
        if not measured:
            return None
        return measured["seconds"] / measured["samples"] if average else measured["seconds"]

    off_time, on_time = complete_seconds(offline), complete_seconds(online)
    applicable = [complete_seconds(segments.get(phase, {}))
                  for phase in applicable_training_phases(record["poc"])]
    inference = component(online, "predictor_inference")
    predictor = component(online, "predictor_training")
    transitions = record["measurements"]["online_transitions"]
    steps = record["measurements"]["predictor_steps"]
    components = online.get("components", {})
    full_predictor_coverage = (
        steps > 0 and all(components.get(name, {}).get("samples") == steps
                          for name in ("predictor_inference", "predictor_training"))
    )
    return {
        "offline_training_seconds": off_time,
        "online_training_seconds": on_time,
        "training_seconds": sum(applicable) if all(t is not None for t in applicable) else None,
        "offline_dqn_seconds": component(offline, "dqn"),
        "online_dqn_seconds": component(online, "dqn"),
        "mean_offline_dqn_step_seconds": component(offline, "dqn", average=True),
        "mean_online_dqn_step_seconds": component(online, "dqn", average=True),
        "predictor_inference_seconds": inference,
        "predictor_training_seconds": predictor,
        "mean_predictor_step_seconds": component(online, "predictor_training", average=True),
        "online_seconds_per_transition": on_time / transitions if on_time is not None and transitions else None,
        "predictor_wall_fraction": (inference + predictor) / on_time if on_time and full_predictor_coverage else None,
    }


def validate_training_timing(record, progress, *, completed, attempt_elapsed=None):
    """Validate host timing boundaries and reconcile samples with returned calls."""
    timing = record["training_timing"]
    mode = record["training_timing_mode"]
    expected = {
        "off": ("disabled", None),
        "cpu_wall": ("measured", "host_monotonic"),
        "cuda_unavailable": ("unsupported_device", None),
    }
    if (mode not in expected or timing["mode"] != mode or timing["unit"] != "seconds"
            or (timing["availability"], timing["clock_domain"]) != expected[mode]):
        raise ValueError("Invalid training timing mode, clock domain, units or availability")
    if mode != "off":
        device_kind = record["execution_environment"]["device"].split(":")[0]
        if (mode, device_kind) not in (("cpu_wall", "cpu"), ("cuda_unavailable", "cuda")):
            raise ValueError("Training timing is incompatible with the execution device")

    def seconds(value):
        return type(value) in (int, float) and math.isfinite(value) and value >= 0

    segments = timing["segments"]
    phases = applicable_training_phases(record["poc"])
    if (not segments.keys() <= set(phases) or (mode != "cpu_wall" and segments)
            or (completed and mode == "cpu_wall" and segments.keys() != set(phases))):
        raise ValueError("Invalid or missing training timing segments")
    last_end = 0
    for phase in phases:
        if phase not in segments:
            continue
        segment = segments[phase]
        start = segment["start_offset_seconds"]
        end = segment["end_offset_seconds"]
        if (not seconds(start) or not seconds(end) or not last_end <= start <= end
                or segment["status"] not in ("complete", "incomplete")
                or (completed and segment["status"] != "complete")):
            raise ValueError(f"{phase}: invalid or overlapping training timing boundaries")
        # Timeout elapsed freezes at detection. Its partial segment can close
        # slightly later as the exception unwinds, before environment cleanup.
        if attempt_elapsed is not None and segment["status"] == "complete" and end > attempt_elapsed:
            raise ValueError(f"{phase}: complete timing extends beyond the attempt")
        last_end = end
        counts = progress.get(phase, {}).get("optimizer_updates", {})
        aware = phase == "online_training" and record["approach"] == "change_aware"
        limits = {"dqn": counts.get("dqn", 0)}
        if aware:
            limits.update(
                predictor_inference=progress.get(phase, {}).get("environment_transitions", 0),
                predictor_training=counts.get("predictor", 0),
            )
        components = segment["components"]
        if not components.keys() <= limits.keys():
            raise ValueError(f"{phase}: unexpected timed component")
        total = 0.0
        for name, limit in limits.items():
            item = components.get(name, {"samples": 0, "seconds": 0.0})
            duration, samples = item["seconds"], item["samples"]
            if (not seconds(duration) or type(samples) is not int or not 0 <= samples <= limit
                    or (samples == 0 and (name in components or duration != 0))
                    or (segment["status"] == "complete" and samples != limit)):
                raise ValueError(f"{phase}: {name} timing does not match observed coverage")
            total += duration
        evaluation_seconds = segment.get("evaluation_seconds", 0.0)
        if not seconds(evaluation_seconds) or evaluation_seconds > end - start:
            raise ValueError(f"{phase}: invalid evaluation time outside training")
        if evaluation_seconds and (phase != "online_training" or record["poc"] != 1):
            raise ValueError(f"{phase}: unexpected checkpoint evaluation time")
        if total > end - start - evaluation_seconds + 1e-9:
            raise ValueError(f"{phase}: component time exceeds enclosing training wall time")
    derived = timing_metrics(record)
    if any(value is not None and not seconds(value) for value in derived.values()):
        raise ValueError("Invalid derived training duration or ratio")
    if record["training_timing_metrics"] != derived:
        raise ValueError("Derived training timing measurements disagree with raw evidence")


def paired_timing_rows(records):
    """Observe each compatible completed seed pair once within a PoC 1 batch."""
    by_index = {}
    for record in records:
        by_index.setdefault(record["run_index"], {})[record["approach"]] = record
    rows = []
    for index, arms in sorted(by_index.items()):
        if not {"fixed_frequency", "change_aware"} <= arms.keys():
            continue
        fixed, aware = arms["fixed_frequency"], arms["change_aware"]
        if compare_runs(fixed, aware)[0] != "PASSED":
            continue
        a, b = fixed["measurements"], aware["measurements"]
        at, bt = fixed["training_timing_metrics"], aware["training_timing_metrics"]

        def difference(left, right):
            return left - right if left is not None and right is not None else None

        saved_seconds = difference(at["training_seconds"], bt["training_seconds"])
        rows.append({
            "run_index": index,
            "training_seed": fixed["reproducibility"]["training_seed"],
            "online_dqn_step_reduction": a["online_dqn_steps"] - b["online_dqn_steps"],
            "online_dqn_steps_per_transition_reduction": difference(
                a["online_dqn_steps_per_transition"], b["online_dqn_steps_per_transition"]
            ),
            "training_seconds_reduction": saved_seconds,
            "training_percent_reduction": (
                100 * saved_seconds / at["training_seconds"]
                if saved_seconds is not None and at["training_seconds"] else None
            ),
            "online_seconds_per_transition_reduction": difference(
                at["online_seconds_per_transition"], bt["online_seconds_per_transition"]
            ),
        })
    return rows


def validate_transition_settings(budget, shift, checkpoints):
    if (type(budget) is not int or type(shift) is not int or not 500 <= shift < budget
            or not isinstance(checkpoints, (list, tuple)) or len(checkpoints) < 2
            or any(type(step) is not int for step in checkpoints)
            or list(checkpoints) != sorted(set(checkpoints))
            or checkpoints[0] <= shift or checkpoints[-1] != budget):
        raise ValueError("Invalid PoC 1 transition budget, shift or evaluation checkpoints")


def poc1_recovery(record):
    """Confirm recovery at the second consecutive qualifying shifted evaluation."""
    adaptation = record["reproducibility"]["poc1_adaptation"]
    checkpoints = [entry for entry in adaptation["checkpoints"] if entry["status"] == "completed"]
    shift = adaptation["shift"]
    baseline = next((entry for entry in checkpoints if not entry["shifted"]), None)
    threshold = RECOVERY_FRACTION * baseline["mean_return"] if baseline is not None else None
    recovery = {
        "status": "incomplete" if record.get("status") != "completed" else (
            "not_recovered_within_budget" if shift is not None and baseline is not None else "not_applicable"
        ),
        "threshold": threshold,
        "confirmation_episode": None,
        "episodes_since_shift": None,
        "transitions_since_shift": None,
    }
    if shift is None or threshold is None:
        return recovery
    immediate = next((entry for entry in checkpoints if entry.get("role") == "immediate_shifted"), None)
    if immediate is not None and immediate["mean_return"] >= threshold:
        # The same pre-shift policy meets the criterion before adapting.
        recovery["status"] = "not_observably_degraded"
        return recovery
    previous_qualified = False
    for entry in checkpoints:
        if not entry["shifted"] or entry.get("role") == "immediate_shifted":
            continue
        qualifies = entry["mean_return"] >= threshold
        if qualifies and previous_qualified:
            recovery.update(
                status="recovered",
                confirmation_episode=entry["episode"],
                episodes_since_shift=entry["episode"] - shift["before_episode"] + 1,
                transitions_since_shift=entry["training_transitions"] - shift["training_transitions_before_shift"],
            )
            break
        previous_qualified = qualifies
    return recovery


def validate_poc1_adaptation(record, progress, *, completed):
    """Reconcile evaluations and recovery against saved episode boundaries."""
    evidence = record["reproducibility"].get("poc1_adaptation")
    if evidence is None:
        if "recovery" in record:
            raise ValueError("Recovery has no checkpoint evidence")
        return
    if (record["poc"] != 1 or evidence["schema"] != ADAPTATION_SCHEMA
            or evidence["evaluation_seeds"] != list(POC1_EVALUATION_SEEDS)):
        raise ValueError("Unsupported PoC 1 adaptation settings")
    online = progress.get("online_training", {})
    episodes = online.get("episodes", [])
    config = record["configuration"]
    budget = config.get("transition_budget")
    transitions = online.get("environment_transitions", 0)
    checkpoints = evidence["checkpoints"]
    shift = evidence["shift"]
    if budget is None:
        expected = [episode for episode in POC1_CHECKPOINTS if episode <= len(episodes)]
        observed = [entry["episode"] for entry in checkpoints]
        if shift is not None:
            if len(episodes) < 60 or shift != {
                "before_episode": 61, "training_transitions_before_shift": episodes[59]["phase_transition_end"],
            }:
                raise ValueError("Shift location disagrees with training history")
        elif len(episodes) > 60:
            raise ValueError("Missing environmental shift location")
    else:
        shift_step = config["shift_transition"]
        checkpoints_at = config["evaluation_transitions"]
        validate_transition_settings(budget, shift_step, checkpoints_at)
        if transitions > budget or (completed and transitions != budget):
            raise ValueError("Online training does not match the transition budget")
        expected = []
        if transitions >= shift_step:
            expected.extend(((shift_step, "nominal_baseline"), (shift_step, "immediate_shifted")))
        expected.extend((step, "post_shift") for step in checkpoints_at if step <= transitions)
        observed = [(entry["training_transitions"], entry["role"]) for entry in checkpoints]
        if shift is not None:
            completed_at_shift = sum(ep["phase_transition_end"] <= shift_step for ep in episodes)
            if transitions < shift_step or shift != {
                "before_episode": completed_at_shift + 1, "training_transitions_before_shift": shift_step,
            }:
                raise ValueError("Shift location disagrees with the transition protocol")
        elif transitions > shift_step:
            raise ValueError("Missing transition-aligned environmental shift")
    if observed != expected[:len(observed)] or (completed and observed != expected):
        raise ValueError("Unexpected PoC 1 evaluation checkpoint sequence")

    evaluation_seconds = 0.0
    returns = {False: [], True: []}
    for index, entry in enumerate(checkpoints):
        episode = entry["episode"]
        duration = entry["evaluation_seconds"]
        step = entry["training_transitions"]
        if budget is None:
            expected_episode = episode
            expected_step = episodes[episode - 1]["phase_transition_end"]
            expected_shifted = episode > 60
        else:
            expected_episode = sum(ep["phase_transition_end"] <= step for ep in episodes)
            expected_step = step
            expected_shifted = entry["role"] != "nominal_baseline"
        if (episode != expected_episode or step != expected_step
                or entry["shifted"] is not expected_shifted
                or type(duration) not in (int, float) or not math.isfinite(duration) or duration < 0):
            raise ValueError("Invalid checkpoint condition, duration or training exposure")
        evaluation_seconds += duration
        if entry["status"] == "incomplete" and not completed and index == len(checkpoints) - 1:
            continue
        values = entry["returns"]
        if (entry["status"] != "completed" or len(values) != len(POC1_EVALUATION_SEEDS)
                or any(type(value) not in (int, float) or not math.isfinite(value) for value in values)
                or not math.isclose(mean(values), entry["mean_return"], rel_tol=1e-12)):
            raise ValueError("Invalid PoC 1 checkpoint return summary")
        returns[entry["shifted"]].extend(values)
    for shifted, phase in ((False, "nominal_evaluation"), (True, "shifted_evaluation")):
        recorded = progress.get(phase, {}).get("episode_rewards", [])
        if returns[shifted] != (recorded if completed else recorded[:len(returns[shifted])]):
            raise ValueError("Checkpoint returns disagree with independent evaluation history")
    segment = record.get("training_timing", {}).get("segments", {}).get("online_training")
    if segment is not None and not math.isclose(segment.get("evaluation_seconds", 0), evaluation_seconds):
        raise ValueError("Training timing exclusion disagrees with checkpoint evaluation time")

    indicators = evidence["indicators"]
    if record["approach"] == "change_aware":
        transitions = online.get("environment_transitions", 0)
        nominal = shift["training_transitions_before_shift"] if shift else transitions
        eligible = max(0, nominal - 500)
        seen = indicators["eligible_pre_shift_transitions"]
        triggers = indicators["pre_shift_triggers"]
        if (indicators["warmup_transitions"] != 500 or indicators["threshold"] != 0.08
                or type(seen) is not int or type(triggers) is not int
                or not 0 <= triggers <= seen <= eligible or (completed and seen != eligible)):
            raise ValueError("Invalid pre-shift change-indicator accounting")
        first = indicators["first_post_shift_trigger"]
        if first is not None:
            index = first["episode"]
            step = first["training_transition"]
            if (shift is None or type(index) is not int or type(step) is not int
                    or not shift["before_episode"] <= index <= len(episodes) + 1
                    or not max(nominal, 500, episodes[index - 2]["phase_transition_end"] if index > 1 else 0) < step <= (
                        episodes[index - 1]["phase_transition_end"] if index <= len(episodes) else transitions
                    )):
                raise ValueError("Invalid first eligible post-shift trigger")
    elif indicators is not None:
        raise ValueError("Fixed-frequency PoC 1 has no change-indicator results")
    if record["recovery"] != poc1_recovery(record):
        raise ValueError("Recovery outcome disagrees with checkpoint evidence")


def compare_runs(left, right):
    """Compare only corresponding attempts using the same execution protocol."""
    a, b = left["reproducibility"], right["reproducibility"]
    common = (left["protocol_version"] == right["protocol_version"]
              and left["execution_environment"] == right["execution_environment"]
              and a["training_seed"] == b["training_seed"])
    if not common:
        return "UNVERIFIED", "Protocol, environment or training seed differs"
    if left.get("measurement_schema_version") != right.get("measurement_schema_version"):
        return "UNVERIFIED", "Measurement schemas differ"
    if (left.get("timing_schema_version") != right.get("timing_schema_version")
            or left.get("training_timing_mode") != right.get("training_timing_mode")):
        return "UNVERIFIED", "Training timing modes or schemas differ"
    timing_keys = ("transition_budget", "shift_transition", "evaluation_transitions")
    if any(left["configuration"].get(key) != right["configuration"].get(key) for key in timing_keys):
        return "UNVERIFIED", "PoC 1 interaction protocols differ"
    if bool(a.get("poc1_adaptation")) != bool(b.get("poc1_adaptation")):
        return "UNVERIFIED", "PoC 1 checkpoint protocols differ"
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
    def __init__(self, timeout_seconds=None, *, training_timing_mode="off"):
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
        self.training_timing_mode = training_timing_mode
        self.training_timing_enabled = training_timing_mode == "cpu_wall"
        self.training_segments = {}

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

    @contextmanager
    def training_segment(self):
        if not self.training_timing_enabled:
            yield
            return
        segment = {
            "start_offset_seconds": perf_counter() - self.started,
            "status": "incomplete",
            "components": {},
        }
        self.training_segments[self.phase] = segment
        try:
            yield
            segment["status"] = "complete"
        finally:
            # Capture partial wall time before environment cleanup or publication.
            segment["end_offset_seconds"] = perf_counter() - self.started

    def record_component(self, name, started):
        elapsed = perf_counter() - started
        components = self.training_segments[self.phase]["components"]
        item = components.setdefault(name, {"seconds": 0.0, "samples": 0})
        item["seconds"] += elapsed
        item["samples"] += 1

    def training_timing(self):
        mode = self.training_timing_mode
        return {
            "mode": mode,
            "availability": {
                "off": "disabled", "cpu_wall": "measured", "cuda_unavailable": "unsupported_device"
            }[mode],
            "unit": "seconds",
            "clock_domain": "host_monotonic" if self.training_timing_enabled else None,
            "segments": self.training_segments,
        }

    def counters(self):
        return self.progress.setdefault(self.phase, {
            "environment_transitions": 0,
            "completed_episodes": 0,
            "episode_rewards": [],
            "partial_episode_reward": None,
            "partial_episode_transitions": 0,
            "episodes": [],
            "scheduled_policy_updates": 0,
            "attempted_policy_updates": 0,
            "skipped_policy_updates": 0,
            "optimizer_updates": {},
        })

    def transition(self, reward, done, *, shifted=False, mixed=False):
        counts = self.counters()
        counts["environment_transitions"] += 1
        partial = counts["partial_episode_reward"]
        total = (0.0 if partial is None else partial) + float(reward)
        counts["partial_episode_transitions"] += 1
        if done:
            counts["completed_episodes"] += 1
            counts["episode_rewards"].append(total)
            counts["episodes"].append({
                "phase": self.phase,
                "episode_index": counts["completed_episodes"],
                "length": counts["partial_episode_transitions"],
                "return": total,
                "phase_transition_end": counts["environment_transitions"],
                "regime": "mixed" if mixed else "shifted" if shifted else "nominal",
            })
            counts["partial_episode_reward"] = None
            counts["partial_episode_transitions"] = 0
        else:
            counts["partial_episode_reward"] = total
        self.check()

    def schedule_policy_updates(self, count):
        # Two calls may be scheduled before the first runs. A timeout in that
        # first call must not count the second as an attempt.
        self.counters()["scheduled_policy_updates"] += count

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
        description="Run the CartPole and BipedalWalker proof-of-concept experiments.",
        epilog=(
            'Verification example: python Prototype.py --verify-results '
            '"results/cartpole/poc1/20261204T100000000000Z-a1b2c3d4e5f6". '
            'Use the actual batch directory printed after your run.'
        ),
    )
    parser.add_argument("--poc", type=int, choices=(*POC_SETTINGS, 4, 5, 6), help="Run just this PoC.")
    parser.add_argument("--transition-protocol", action="store_true",
                        help="Use matched final interaction budgets (requires --poc 1).")
    parser.add_argument(
        "--runs", type=int,
        help="Repeated executions per selected PoC (default: 1). " + REPETITION_NOTE,
    )
    parser.add_argument(
        "--timeout", type=float, metavar="SECONDS",
        help="Cooperative per-attempt deadline (default: unlimited). Blocked calls can overrun.",
    )
    parser.add_argument(
        "--training-timing", choices=("auto", "off"), default=None,
        help="Stage 3B CPU training timings (default: auto). CUDA timing is unavailable.",
    )
    parser.add_argument("--storage-info", action="store_true",
                        help="Read-only report of generated data and free disk space.")
    parser.add_argument("--storage-warning-mib", type=float, default=DEFAULT_STORAGE_WARNING_MIB,
                        metavar="MIB", help="Warn above this generated-data size (default: 1024 MiB).")
    parser.add_argument("--min-free-mib", type=float, default=DEFAULT_MIN_FREE_MIB,
                        metavar="MIB", help="Warn below this free space (default: 256 MiB).")
    parser.add_argument("--verify-results", type=Path, nargs="+", metavar="BATCH_DIR",
                        help="Read-only verification of saved CartPole or Walker batches.")
    for name, option in (("steps", "steps"), ("shift_step", "shift"),
                         ("eval_interval", "eval-interval"), ("warmup", "warmup")):
        parser.add_argument(f"--walker-{option}", dest=f"walker_{name}", type=int,
                            help=f"Override the Walker {option} planning setting (warmup is PoC 4 only).")
    dataset_commands = parser.add_mutually_exclusive_group()
    dataset_commands.add_argument("--collect-walker-dataset", nargs="?", type=int, const=50000,
                                  metavar="COUNT", help="Collect and save nominal Walker experience once.")
    dataset_commands.add_argument("--verify-walker-dataset", type=Path, metavar="FILE",
                                  help="Read-only check of the saved Walker dataset.")
    parser.add_argument("--walker-dataset", type=Path, help="Saved dataset for PoCs 5 and 6 (default: 50,000 transitions).")
    parser.add_argument("--offline-updates", type=int, help="Offline SAC cycle budget for PoCs 5 and 6 (default: 10,000).")
    parser.add_argument("--pretraining-batch", type=Path,
                        help="Restore PoC 6 from the corresponding runs in this verified PoC 5 batch.")
    args = parser.parse_args(argv)
    if (args.walker_dataset is not None or args.offline_updates is not None) and args.poc not in (5, 6):
        parser.error("--walker-dataset and --offline-updates require --poc 5 or 6")
    if args.pretraining_batch is not None and args.poc != 6:
        parser.error("--pretraining-batch requires --poc 6")
    if args.offline_updates is not None and args.offline_updates < 1:
        parser.error("--offline-updates must be positive")
    if args.collect_walker_dataset is not None or args.verify_walker_dataset is not None:
        if args.collect_walker_dataset is not None and (
            args.collect_walker_dataset < 10 or args.collect_walker_dataset % 10
        ):
            parser.error("Dataset transition count must be a positive multiple of ten")
        if (args.poc is not None or args.runs is not None or args.verify_results or args.storage_info
                or args.training_timing is not None or (args.verify_walker_dataset and args.timeout is not None)):
            parser.error("Dataset commands must be run separately from experiment and reporting commands")
    walker_overrides = {name: getattr(args, f"walker_{name}") for name in (
        "steps", "shift_step", "eval_interval", "warmup"
    ) if getattr(args, f"walker_{name}") is not None}
    if walker_overrides and args.poc not in (4, 6):
        parser.error("Walker budget options require --poc 4 or 6")
    if args.walker_warmup is not None and args.poc == 6:
        parser.error("--walker-warmup is only applicable to PoC 4")
    args.walker_settings = {**WALKER_DEFAULTS, **walker_overrides}
    if args.poc == 4:
        try:
            validate_walker_settings(args.walker_settings)
        except ValueError as error:
            parser.error(str(error))
    if args.poc == 6:
        try:
            validate_walker_hybrid_budget(args.walker_settings)
        except ValueError as error:
            parser.error(str(error))
    if args.transition_protocol and (args.poc != 1 or args.verify_results or args.storage_info):
        parser.error("--transition-protocol requires --poc 1 and cannot be used with read-only commands")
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
        value is not None for value in (args.poc, args.runs, args.timeout, args.training_timing)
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


def print_attempt_duration(status, attempt_observation):
    allowance = attempt_observation["timeout_seconds"]
    allowance_text = "Unlimited" if allowance is None else f"{allowance:g} s"
    elapsed = attempt_observation["elapsed_seconds"]
    duration_line = (
        f"Attempt {status.upper()} | total execution: {elapsed:.3f} s "
        f"| timeout allowance: {allowance_text}"
    )
    if status == "timeout":
        duration_line += f" | deadline overrun: {attempt_observation['deadline_overrun_seconds']:.3f} s"
    print(duration_line)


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
            "measurement_schema_version": MEASUREMENT_SCHEMA,
            "individual_verification": {"status": "UNVERIFIED"},
            "cross_run_verification": {"status": "UNVERIFIED", "reason": "No compatible saved counterpart"},
        }
        interruption = None
        print(f"\nPoC {poc} | Run {run_index} | {approach.replace('_', ' ')}")
        execution = AttemptExecution(
            metadata.get("timeout_seconds"), training_timing_mode=metadata["training_timing_mode"]
        )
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
                record["measurements"] = measure_progress(execution.progress, poc)
                validate_measurements(record, execution.progress, completed=True)
                record["training_timing"] = execution.training_timing()
                record["training_timing_metrics"] = timing_metrics(record)
                validate_training_timing(record, execution.progress, completed=True)
                if poc == 1:
                    completed_record = {**record, "status": "completed"}
                    record["recovery"] = poc1_recovery(completed_record)
                    completed_record["recovery"] = record["recovery"]
                    validate_poc1_adaptation(completed_record, execution.progress, completed=True)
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

        if record["reproducibility"].get("poc1_adaptation") is not None:
            record["recovery"] = poc1_recovery(record)
            recovery = record["recovery"]
            if recovery["status"] == "recovered":
                print(f"  Recovery confirmed after {recovery['episodes_since_shift']} shifted episodes "
                      f"and {recovery['transitions_since_shift']} training transitions.")
            else:
                print(f"  Recovery: {recovery['status'].replace('_', ' ')}.")
        attempt_observation = execution.observation()
        attempt_observation["termination_reason"] = (
            record["error"]["message"] if "error" in record else "Configured budget completed"
        )
        # Failure evidence may contain non-finite values; keep them as strings for strict JSON.
        record["attempt_execution"] = json.loads(json.dumps(attempt_observation), parse_constant=str)
        if "measurements" not in record:
            try:
                record["measurements"] = measure_progress(execution.progress, poc)
            except (ValueError, TypeError, KeyError) as error:
                record["measurements"] = None
                record["individual_verification"] = {"status": "FAILED", "reason": str(error)}
        # Keep invalid numerical evidence compatible with strict JSON.
        record["measurements"] = json.loads(json.dumps(record["measurements"]), parse_constant=str)
        record.setdefault("training_timing", execution.training_timing())
        if "training_timing_metrics" not in record:
            try:
                record["training_timing_metrics"] = (
                    timing_metrics(record) if record["measurements"] is not None else None
                )
            except (ValueError, TypeError, KeyError, ZeroDivisionError) as error:
                record["training_timing_metrics"] = None
                record["individual_verification"] = {"status": "FAILED", "reason": str(error)}
        if record["status"] != "completed" and record["training_timing_metrics"] is not None:
            try:
                validate_training_timing(
                    record, execution.progress, completed=False, attempt_elapsed=attempt_observation["elapsed_seconds"]
                )
            except (ValueError, TypeError, KeyError, ZeroDivisionError) as error:
                record["individual_verification"] = {"status": "FAILED", "reason": str(error)}
                print(f"Partial training timing failed validation: {error}", file=sys.stderr)
        # Preserve invalid raw evidence in strict JSON instead of dropping the attempt.
        for key in ("training_timing", "training_timing_metrics"):
            record[key] = json.loads(json.dumps(record[key]), parse_constant=str)
        total_time = (record["training_timing_metrics"] or {}).get("training_seconds")
        if isinstance(total_time, (int, float)):
            print(f"  Training-only wall time: {total_time:.3f} s")
        else:
            availability = record["training_timing"]["availability"]
            reason = "incomplete training" if availability == "measured" else availability.replace("_", " ")
            print(f"  Complete training timing unavailable ({reason}).")
        m = record["measurements"]
        if m is not None:
            rate = m["online_dqn_steps_per_transition"]
            rate_text = f"{rate:.4f}" if isinstance(rate, (int, float)) else "N/A"
            print(
                f"  Observed transitions: {m['total_transitions']} total "
                f"({m['dataset_transitions']} collection, {m['online_transitions']} online, "
                f"{m['evaluation_transitions']} evaluation) | DQN steps: {m['dqn_steps']} "
                f"({m['offline_dqn_steps']} offline, {m['online_dqn_steps']} online) "
                f"| predictor steps: {m['predictor_steps']} | online DQN steps/transition: {rate_text}"
            )
        print_attempt_duration(record["status"], attempt_observation)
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
    if any(record.get("measurement_schema_version") != metadata.get("measurement_schema_version")
           for record in records):
        raise ValueError("Cannot aggregate incompatible measurement schemas")
    if any((record.get("timing_schema_version"), record.get("training_timing_mode")) !=
           (metadata.get("timing_schema_version"), metadata.get("training_timing_mode")) for record in records):
        raise ValueError("Cannot aggregate incompatible training timing modes or schemas")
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
            "measurement_schema_version": metadata.get("measurement_schema_version"),
            "timing_schema_version": metadata.get("timing_schema_version"),
            "training_timing_mode": metadata.get("training_timing_mode"),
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
            "recovered": sum(record.get("recovery", {}).get("status") == "recovered" for record in usable),
            "not_observably_degraded": sum(
                record.get("recovery", {}).get("status") == "not_observably_degraded" for record in usable
            ),
            "not_recovered_within_budget": sum(
                record.get("recovery", {}).get("status") == "not_recovered_within_budget" for record in usable
            ),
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
        for metric in MEASUREMENT_COLUMNS:
            values = [record["measurements"][metric] for record in usable if record["measurements"][metric] is not None]
            row[f"{metric}_mean"] = mean(values) if values else None
            row[f"{metric}_std"] = stdev(values) if len(values) > 1 else None
        for metric in TIMING_COLUMNS:
            samples = [record["training_timing_metrics"][metric] for record in usable
                       if record["training_timing_metrics"][metric] is not None]
            row[f"{metric}_samples"] = len(samples)
            row[f"{metric}_mean"] = mean(samples) if samples else None
            row[f"{metric}_std"] = stdev(samples) if len(samples) > 1 else None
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
    if poc == 1 and metadata.get("timing_schema_version") == TIMING_SCHEMA:
        pairs = paired_timing_rows(saved_results)
        with StringIO(newline="") as output:
            writer = csv.DictWriter(output, fieldnames=PAIR_COLUMNS)
            writer.writeheader()
            writer.writerows(pairs)
            publish_result_file(batch_dir / "timing_pairs.csv", output.getvalue())
        print(f"  Compatible paired reductions saved: {len(pairs)}")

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


# Shared Walker evidence validation, batch execution and result summaries (PoCs 4–6).
WALKER_METRICS = (
    "nominal_mean", "immediate_shifted_mean", "final_shifted_mean", "recovery_transitions",
    "training_seconds", "transitions_per_second", "evaluation_seconds", "predictor_seconds",
    "training_transitions", "actor_steps", "critic_steps", "temperature_steps", "predictor_steps", "sac_cycles",
)


def walker_metrics(record):
    data = record["walker"]
    progress = record["attempt_execution"]["progress_by_phase"].get("online_training", {})
    updates = progress.get("optimizer_updates", {})
    elapsed = data.get("training_seconds")
    result = walker_outcome(data.get("checkpoints", []), record["configuration"],
                            record["status"] == "completed")
    checkpoints = [c for c in data.get("checkpoints", []) if c["status"] == "completed"]
    final = next((mean(c["returns"]) for c in reversed(checkpoints) if c["role"] == "post_shift"), None)
    predictor = data.get("predictor_training_seconds")
    return {
        **{key: result[key] for key in ("nominal_mean", "immediate_shifted_mean", "recovery_transitions")},
        "final_shifted_mean": final,
        "training_seconds": elapsed,
        "training_transitions": progress.get("environment_transitions", 0),
        "transitions_per_second": progress.get("environment_transitions", 0) / elapsed if elapsed else None,
        "evaluation_seconds": data.get("evaluation_seconds"),
        "predictor_seconds": predictor + data["predictor_inference_seconds"] if predictor is not None else None,
        **{f"{key}_steps": updates.get(key, 0) for key in ("actor", "critic", "temperature", "predictor")},
        "sac_cycles": data.get("sac_cycles", 0),
    }


def validate_walker_episode_history(progress, shift_step, *, legacy_shift_label=False):
    """Check the saved history against the live transition counter, including its unfinished tail."""
    if not progress:
        return
    total = progress["environment_transitions"]
    partial = progress["partial_episode_transitions"]
    episodes = progress["episodes"]
    count = progress["completed_episodes"]
    if any(type(value) is not int or value < 0 for value in (total, partial, count)) or count != len(episodes):
        raise ValueError("Invalid Walker episode or transition counts")
    end = 0
    for index, episode in enumerate(episodes, 1):
        length = episode["length"]
        if type(length) is not int or length <= 0:
            raise ValueError("Invalid Walker episode length")
        start, end = end, end + length
        regime = "nominal" if end <= shift_step else "shifted" if start >= shift_step else "mixed"
        valid_regimes = {"mixed", "shifted"} if regime == "mixed" and legacy_shift_label else {regime}
        reward = episode["return"]
        if (episode["phase"] != "online_training" or episode["episode_index"] != index
                or episode["phase_transition_end"] != end or episode["regime"] not in valid_regimes
                or type(reward) not in (int, float) or not math.isfinite(reward)):
            raise ValueError(f"Invalid Walker history at episode {index}")
    reward = progress["partial_episode_reward"]
    if (end + partial != total or progress["episode_rewards"] != [episode["return"] for episode in episodes]
            or (partial and (type(reward) not in (int, float) or not math.isfinite(reward)))
            or (not partial and reward is not None)):
        raise ValueError("Walker episode history or partial progress does not reconcile")


def validate_walker_record(record):
    settings, data = record["configuration"], record["walker"]
    validate_walker_settings(settings)
    completed = record["status"] == "completed"
    aware = record["approach"] == "change_aware"
    if (record["schema"] != WALKER_SCHEMA or record["approach"] not in WALKER_APPROACHES
            or record["status"] not in ("completed", "timeout", "interrupted", "failed")):
        raise ValueError("Invalid PoC 4 protocol or run identity")
    progress = record["attempt_execution"]["progress_by_phase"].get("online_training", {})
    transitions = progress.get("environment_transitions", 0)
    if not 0 <= transitions <= settings["steps"] or (completed and transitions != settings["steps"]):
        raise ValueError("PoC 4 training transition budget mismatch")
    # PoC 4 has always labelled episodes by their final transition's regime.
    validate_walker_episode_history(progress, settings["shift_step"], legacy_shift_label=True)
    if completed and sum(data["episode_endings"].values()) != progress["completed_episodes"]:
        raise ValueError("PoC 4 episode endings do not reconcile")
    updates = progress.get("optimizer_updates", {})
    if not updates.keys() <= {"actor", "critic", "temperature", "predictor"} or any(
        type(count) is not int or count < 0 for count in updates.values()
    ):
        raise ValueError("Invalid PoC 4 optimiser counts")
    cycles = data.get("sac_cycles", 0)
    if not cycles <= updates.get("temperature", 0) <= updates.get("actor", 0) <= updates.get("critic", 0):
        raise ValueError("PoC 4 optimiser counts disagree with completed cycles")
    if completed:
        max_cycles = settings["steps"] - settings["warmup"]
        if (any(updates.get(key, 0) != cycles for key in ("actor", "critic", "temperature"))
                or (cycles > 2 * max_cycles if aware else cycles != max_cycles)):
            raise ValueError("PoC 4 completed cycle accounting mismatch")
        predictor_expected = (3 * settings["warmup"] // 4 + max_cycles) if aware else 0
        if updates.get("predictor", 0) != predictor_expected:
            raise ValueError("PoC 4 predictor count mismatch")
        if data["shift_step"] != settings["shift_step"]:
            raise ValueError("PoC 4 shift location mismatch")
        root_seed = 100 + record["run_index"]
        expected_seeds = {name: derive_seed(root_seed, WALKER_SCHEMA, name) % (2**63) for name in (
            "environment", "warmup", "exploration", "replay", "sac_update", "scheduler"
        )}
        models = {"actor": 44, "critics": 45, "targets": 45}
        if aware:
            models["predictor"] = 46
        if (data["training_seed"] != root_seed or data["seeds"] != expected_seeds
                or data["fingerprints"].keys() != models.keys() or not is_sha256(data["warmup_sha256"])):
            raise ValueError("PoC 4 seed or model provenance mismatch")
        for name, seed in models.items():
            model = data["fingerprints"][name]
            if (model["initialisation_seed"] != seed or not is_sha256(model["initial_sha256"])
                    or model["initial_sha256"] != model["reference_sha256"]
                    or model["optimizer_fresh"] is not (None if name == "targets" else True)):
                raise ValueError("PoC 4 initialisation evidence mismatch")
        if data["fingerprints"]["critics"]["initial_sha256"] != data["fingerprints"]["targets"]["initial_sha256"]:
            raise ValueError("PoC 4 target critic initialisation mismatch")

    checkpoints = data.get("checkpoints", [])
    expected = [("nominal", settings["shift_step"]), ("immediate_shifted", settings["shift_step"])]
    expected += [("post_shift", step) for step in walker_post_checkpoints(settings)]
    observed = [(entry["role"], entry["step"]) for entry in checkpoints]
    if observed != expected[:len(observed)] or (completed and observed != expected):
        raise ValueError("PoC 4 checkpoint schedule mismatch")
    for index, entry in enumerate(checkpoints):
        lengths = entry["lengths"]
        if (entry["step"] > transitions or not math.isfinite(entry["seconds"]) or entry["seconds"] < 0
                or len(lengths) != len(entry["returns"])
                or any(type(length) is not int or length <= 0 for length in lengths)
                or entry["transitions"] < sum(lengths)
                or (entry["status"] == "completed" and entry["transitions"] != sum(lengths))
                or any(not math.isfinite(value) for value in entry["returns"])
                or len(entry["returns"]) > len(settings["eval_seeds"])
                or (entry["status"] == "completed" and len(entry["returns"]) != len(settings["eval_seeds"]))
                or (entry["status"] != "completed" and (
                    completed or index != len(checkpoints) - 1 or entry["status"] != "incomplete"
                ))):
            raise ValueError("Invalid PoC 4 checkpoint evidence")

    calibration = data.get("calibration")
    if (calibration is not None and not aware) or (completed and aware and calibration is None):
        raise ValueError("PoC 4 detector calibration applicability mismatch")
    if calibration is not None:
        scale = np.asarray(calibration["scales"])
        scores = np.asarray(calibration["scores"])
        mean_squared = np.asarray(calibration["mean_squared_residuals"])
        fit = 3 * settings["warmup"] // 4
        if (calibration["fit_transitions"] != fit or calibration["held_out_transitions"] != len(scores)
                or len(scores) != settings["warmup"] - fit or calibration["quantile"] != settings["detector_quantile"]
                or scale.shape != (24,) or mean_squared.shape != (24,)
                or not np.isfinite(mean_squared).all() or np.any(mean_squared < 0)
                or not np.isfinite(scale).all()
                or not np.allclose(scale, np.maximum(np.sqrt(mean_squared), settings["scale_floor"]))
                or not np.isfinite(scores).all() or np.any(scores < 0)
                or not math.isclose(calibration["threshold"], float(np.quantile(scores, settings["detector_quantile"])))):
            raise ValueError("PoC 4 nominal calibration mismatch")
    eligible = data.get("eligible_pre_shift", 0)
    if not 0 <= data.get("pre_shift_triggers", 0) <= eligible <= max(
        0, min(transitions, settings["shift_step"]) - settings["warmup"]
    ) or (completed and aware and eligible != settings["shift_step"] - settings["warmup"]):
        raise ValueError("PoC 4 pre-shift indicator accounting mismatch")
    trigger = data.get("first_post_shift_trigger")
    if trigger is not None and (not aware or not settings["shift_step"] < trigger <= transitions):
        raise ValueError("PoC 4 first shifted indicator mismatch")
    for name in ("training_seconds", "evaluation_seconds", "predictor_inference_seconds",
                 "predictor_training_seconds"):
        value = data.get(name)
        if value is not None and (not math.isfinite(value) or value < 0):
            raise ValueError("Invalid PoC 4 wall time")
    if "evaluation_seconds" in data and not math.isclose(
        data["evaluation_seconds"], sum(entry.get("seconds", 0) for entry in checkpoints)
    ):
        raise ValueError("PoC 4 evaluation time mismatch")
    elapsed = record["attempt_execution"]["elapsed_seconds"]
    deadline = record["attempt_execution"]["timeout_seconds"]
    if (not math.isfinite(elapsed) or elapsed < 0 or deadline != record["timeout_seconds"]
            or (deadline is not None and completed and elapsed >= deadline)
            or (record["status"] == "timeout" and (
                deadline is None or elapsed < deadline or not record["attempt_execution"]["timeout_phase"]
            ))):
        raise ValueError("Invalid PoC 4 deadline evidence")
    metrics = walker_metrics(record)
    if metrics["predictor_seconds"] is not None and metrics["predictor_seconds"] > metrics["training_seconds"]:
        raise ValueError("PoC 4 predictor time exceeds training wall time")
    if (record["metrics"] != metrics
            or record["recovery"] != walker_outcome(checkpoints, settings, completed)):
        raise ValueError("PoC 4 derived measurements disagree with saved evidence")


def validate_walker_pair(fixed, aware):
    for field in ("configuration", "run_index", "execution_environment", "timeout_seconds", "training_timing_mode"):
        if fixed[field] != aware[field]:
            raise ValueError(f"Incompatible PoC 4 pair: {field}")
    for name in ("training_seed", "seeds", "warmup_sha256"):
        if fixed["walker"][name] != aware["walker"][name]:
            raise ValueError("PoC 4 pair seed mismatch")
    for name in ("actor", "critics", "targets"):
        if fixed["walker"]["fingerprints"][name] != aware["walker"]["fingerprints"][name]:
            raise ValueError("PoC 4 pair initialisation mismatch")


WALKER_OFFLINE_METRICS = (
    "nominal_mean", "final_shifted_mean", "training_seconds", "evaluation_seconds",
    "training_transitions", "evaluation_transitions", "actor_steps", "critic_steps",
    "temperature_steps", "sac_cycles",
)


def walker_offline_metrics(record):
    data = record["walker"]
    progress = record["attempt_execution"]["progress_by_phase"].get("offline_training", {})
    updates = progress.get("optimizer_updates", {})
    checkpoints = data.get("checkpoints", [])
    returns = {c["role"]: mean(c["returns"]) for c in checkpoints if c["status"] == "completed"}
    return {
        "nominal_mean": returns.get("nominal"), "final_shifted_mean": returns.get("shifted"),
        "training_seconds": data.get("training_seconds"),
        "evaluation_seconds": sum(c.get("seconds", 0) for c in checkpoints),
        "training_transitions": progress.get("environment_transitions", 0),
        "evaluation_transitions": sum(c["transitions"] for c in checkpoints),
        **{f"{key}_steps": updates.get(key, 0) for key in ("actor", "critic", "temperature")},
        "sac_cycles": data.get("sac_cycles", 0),
    }


def validate_walker_offline_record(record, folder):
    """Reconcile saved cycles, evaluation, time and the pretraining boundary."""
    data, settings = record["walker"], record["configuration"]
    attempt = record["attempt_execution"]
    elapsed, deadline = attempt["elapsed_seconds"], attempt["timeout_seconds"]
    completed = record["status"] == "completed"
    if (record["schema"] != WALKER_OFFLINE_SCHEMA or record["poc"] != 5
            or record["status"] not in ("completed", "timeout", "interrupted", "failed")
            or record["approach"] != "offline" or not math.isfinite(elapsed) or elapsed < 0
            or deadline != record["timeout_seconds"]
            or (completed and deadline is not None and elapsed >= deadline)
            or (record["status"] == "timeout" and (
                deadline is None or elapsed < deadline or not attempt["timeout_phase"]
            ))):
        raise ValueError("Invalid PoC 5 protocol or deadline evidence")
    metrics = walker_offline_metrics(record)
    if metrics != record["metrics"] or metrics["training_transitions"] != 0:
        raise ValueError("PoC 5 metrics disagree or training used live transitions")
    kinds = ("actor_steps", "critic_steps", "temperature_steps")
    cycles, budget = metrics["sac_cycles"], settings["offline_updates"]
    if not 0 <= cycles <= budget or any(not cycles <= metrics[key] <= min(cycles + 1, budget) for key in kinds):
        raise ValueError("PoC 5 optimiser counters disagree with completed cycles")
    checkpoints = data.get("checkpoints", [])
    roles = [c["role"] for c in checkpoints]
    if roles != ["nominal", "shifted"][:len(roles)] or settings["eval_seeds"] != WALKER_DEFAULTS["eval_seeds"]:
        raise ValueError("Unexpected PoC 5 evaluation settings")
    for checkpoint in checkpoints:
        lengths, returns = checkpoint["lengths"], checkpoint["returns"]
        count = len(settings["eval_seeds"])
        done = checkpoint["status"] == "completed"
        if (checkpoint["step"] != 0 or checkpoint["status"] not in ("completed", "incomplete")
                or len(lengths) != len(returns) or len(lengths) > count
                or any(type(n) is not int or n <= 0 for n in lengths)
                or not all(math.isfinite(r) for r in returns)
                or sum(lengths) > checkpoint["transitions"]
                or (done and (len(lengths) != count or sum(lengths) != checkpoint["transitions"]))
                or not math.isfinite(checkpoint["seconds"]) or checkpoint["seconds"] < 0):
            raise ValueError("Invalid PoC 5 evaluation evidence")
    training = metrics["training_seconds"]
    # Timeout durations stop at detection; a segment can still include cleanup
    # after that timestamp. The nesting bound applies to completed attempts.
    if ((training is not None and (not math.isfinite(training) or training < 0))
            or (completed and (training or 0) + metrics["evaluation_seconds"] > elapsed + 1e-9)):
        raise ValueError("Invalid PoC 5 training or evaluation duration")
    if not completed:
        return
    if (cycles != budget or any(metrics[key] != budget for key in kinds)
            or roles != ["nominal", "shifted"] or any(c["status"] != "completed" for c in checkpoints)
            or (training is not None) != (record["training_timing_mode"] == "cpu_wall")):
        raise ValueError("PoC 5 completed record is missing budget, timing or evaluation evidence")
    root = 100 + record["run_index"]
    if data["training_seed"] != root or data["seeds"] != {
        name: derive_seed(root, WALKER_PRETRAIN_SCHEMA, name) % (2**63)
        for name in ("replay", "sac_update")
    }:
        raise ValueError("PoC 5 pretraining seed mismatch")
    for name, seed, fresh in (("actor", 44, True), ("critics", 45, True), ("targets", 45, None)):
        fingerprint = data["fingerprints"][name]
        if (fingerprint["status"] != "PASSED" or fingerprint["initialisation_seed"] != seed
                or not is_sha256(fingerprint["initial_sha256"])
                or fingerprint["initial_sha256"] != fingerprint["reference_sha256"]
                or fingerprint["optimizer_fresh"] is not fresh):
            raise ValueError(f"Invalid PoC 5 initialisation evidence: {name}")
    return read_walker_boundary(data["pretraining"], cycles, folder, record["run_index"])


def read_walker_boundary(boundary, cycles, folder, run_index):
    filename = f"pretraining_{run_index:03d}.pt"
    if (boundary["file"] != filename or boundary["schema"] != WALKER_PRETRAIN_SCHEMA
            or boundary["cycles"] != cycles or not math.isfinite(boundary["alpha"]) or boundary["alpha"] <= 0):
        raise ValueError("Invalid PoC 5 pretraining boundary")
    encoded = (folder / filename).read_bytes()
    if hashlib.sha256(encoded).hexdigest() != boundary["file_sha256"]:
        raise ValueError("PoC 5 pretraining checkpoint checksum mismatch")
    # Only load tensor/state data. The boundary contains model weights and Adam
    # moments so a future hybrid phase can continue from the same trained state.
    try:
        state = torch.load(BytesIO(encoded), map_location="cpu", weights_only=True)
    except (RuntimeError, ValueError, EOFError) as error:
        raise ValueError("Unreadable PoC 5 pretraining checkpoint") from error
    for name in ("actor", "critics", "targets"):
        weights = state[name]
        if fingerprint_arrays({key: tensor.numpy() for key, tensor in weights.items()}) != boundary["model_sha256"][name]:
            raise ValueError(f"PoC 5 pretraining weights mismatch: {name}")
    if not math.isclose(state["log_alpha"].exp().item(), boundary["alpha"], rel_tol=1e-6):
        raise ValueError("PoC 5 entropy temperature mismatch")
    for name in ("actor_optimizer", "critic_optimizer", "alpha_optimizer"):
        opt = state[name]
        parameter_ids = {i for group in opt["param_groups"] for i in group["params"]}
        if not parameter_ids or set(opt["state"]) != parameter_ids or any(
            float(values["step"]) != cycles for values in opt["state"].values()
        ):
            raise ValueError(f"PoC 5 pretraining optimiser step mismatch: {name}")
    return state


WALKER_SAC_STEP_TYPES = ("actor", "critic", "temperature")
WALKER_HYBRID_METRICS = (
    "pretrained_nominal_mean", "pretrained_shifted_mean", "nominal_mean", "immediate_shifted_mean",
    "final_shifted_mean", "recovery_transitions", "offline_training_seconds", "online_training_seconds",
    "training_seconds", "checkpoint_load_seconds", "evaluation_seconds", "evaluation_transitions",
    "offline_training_transitions", "online_training_transitions", "training_transitions",
    "offline_sac_cycles", "inherited_sac_cycles", "online_sac_cycles", "sac_cycles",
    "executed_sac_cycles",
    *(f"{phase}{kind}_steps" for phase in ("offline_", "inherited_", "online_", "", "executed_")
      for kind in WALKER_SAC_STEP_TYPES),
)


def walker_hybrid_metrics(record):
    evidence = record["walker"]
    offline, online = evidence.get("offline", {}), evidence.get("online", {})
    progress = record["attempt_execution"]["progress_by_phase"]
    checkpoints = evidence.get("checkpoints", [])
    means = {row["role"]: mean(row["returns"]) for row in checkpoints if row["status"] == "completed"}
    out = walker_outcome(checkpoints, record["configuration"], record["status"] == "completed")
    durations = [part["training_seconds"] for part in (offline, online) if part.get("training_seconds") is not None]
    restored = offline.get("mode") == "restored"
    offline_cycles = offline.get("sac_cycles", 0)
    online_cycles = online.get("sac_cycles", 0)
    result = {
        **{f"{role}_mean": means.get(role) for role in ("pretrained_nominal", "pretrained_shifted")},
        **{key: out[key] for key in ("nominal_mean", "immediate_shifted_mean", "recovery_transitions")},
        "final_shifted_mean": means.get("post_shift"),
        "offline_training_seconds": offline.get("training_seconds"),
        "online_training_seconds": online.get("training_seconds"),
        "training_seconds": sum(durations) if durations else None,
        "checkpoint_load_seconds": offline.get("checkpoint_load_seconds"),
        "evaluation_seconds": sum(row.get("seconds", 0) for row in checkpoints),
        "evaluation_transitions": sum(row["transitions"] for row in checkpoints),
        "offline_sac_cycles": offline_cycles,
        "inherited_sac_cycles": offline_cycles if restored else 0,
        "online_sac_cycles": online_cycles,
        "sac_cycles": offline_cycles + online_cycles,
        "executed_sac_cycles": online_cycles + (0 if restored else offline_cycles),
    }
    for phase in ("offline", "online"):
        counts = progress.get(f"{phase}_training", {})
        result[f"{phase}_training_transitions"] = counts.get("environment_transitions", 0)
        updates = offline.get("inherited_steps", {}) if phase == "offline" and restored else counts.get("optimizer_updates", {})
        for kind in WALKER_SAC_STEP_TYPES:
            result[f"{phase}_{kind}_steps"] = updates.get(kind, 0)
    result["training_transitions"] = result["offline_training_transitions"] + result["online_training_transitions"]
    for kind in WALKER_SAC_STEP_TYPES:
        result[f"inherited_{kind}_steps"] = result[f"offline_{kind}_steps"] if restored else 0
        result[f"{kind}_steps"] = result[f"offline_{kind}_steps"] + result[f"online_{kind}_steps"]
        result[f"executed_{kind}_steps"] = result[f"{kind}_steps"] - result[f"inherited_{kind}_steps"]
    return result


def set_walker_hybrid_metrics(record):
    record["recovery"] = walker_outcome(record["walker"].get("checkpoints", []), record["configuration"],
                                        record["status"] == "completed")
    record["metrics"] = walker_hybrid_metrics(record)


def validate_walker_hybrid_record(record, folder):
    settings, evidence = record["configuration"], record["walker"]
    validate_walker_hybrid_budget(settings)
    attempt = record["attempt_execution"]
    elapsed, deadline = attempt["elapsed_seconds"], attempt["timeout_seconds"]
    completed = record["status"] == "completed"
    if (record["schema"] != WALKER_HYBRID_SCHEMA or record["poc"] != 6 or record["approach"] != "hybrid"
            or record["status"] not in ("completed", "timeout", "interrupted", "failed")
            or deadline != record["timeout_seconds"] or not math.isfinite(elapsed) or elapsed < 0
            or (completed and deadline is not None and elapsed >= deadline)
            or (record["status"] == "timeout" and
                (deadline is None or elapsed < deadline or not attempt["timeout_phase"]))):
        raise ValueError("Invalid PoC 6 protocol or deadline evidence")
    if (settings["replay_capacity"] != WALKER_HYBRID_CAPACITY
            or any(settings[key] != WALKER_DEFAULTS[key] for key in WALKER_OFFLINE_KEYS if key != "offline_updates")
            or settings["offline_updates"] < 1):
        raise ValueError("Invalid PoC 6 replay or SAC settings")
    offline, online = evidence["offline"], evidence["online"]
    restored = settings["pretraining_batch"] is not None
    if offline["mode"] != ("restored" if restored else "fresh") or online["seeds"] != walker_hybrid_seeds(record["run_index"]):
        raise ValueError("Unexpected PoC 6 pretraining mode or online seeds")
    metrics = walker_hybrid_metrics(record)
    checkpoints = evidence["checkpoints"]
    if (metrics != record["metrics"] or record["recovery"] != walker_outcome(checkpoints, settings, completed)
            or metrics["offline_training_transitions"] != 0
            or (restored and "offline_training" in attempt["progress_by_phase"])):
        raise ValueError("PoC 6 derived metrics or offline interaction counts disagree")
    steps = metrics["online_training_transitions"]
    validate_walker_episode_history(attempt["progress_by_phase"].get("online_training", {}), settings["shift_step"])
    if not 0 <= steps <= settings["steps"] or steps != online["replay_insertions"]:
        raise ValueError("PoC 6 live interaction and replay insertion counts disagree")
    if "resident_offline" in online:
        expected = max(0, min(50000, WALKER_HYBRID_CAPACITY - steps))
        if (online["resident_offline"] != expected
                or online["resident_online"] != min(steps + 50000, WALKER_HYBRID_CAPACITY) - expected):
            raise ValueError("PoC 6 replay composition does not reconcile")
    shift = settings["shift_step"]
    if (online["shift_step"] not in (None, shift) or (steps < shift and online["shift_step"] is not None)
            or (steps > shift and online["shift_step"] != shift)
            or online["first_scaled_transition"] != (shift + 1 if steps > shift else None)):
        raise ValueError("PoC 6 shift ordering is inconsistent")
    for phase, limit in (("offline", settings["offline_updates"]), ("online", steps)):
        cycles = metrics[f"{phase}_sac_cycles"]
        if not 0 <= cycles <= limit or any(
            not cycles <= metrics[f"{phase}_{kind}_steps"] <= min(limit, cycles + 1) for kind in WALKER_SAC_STEP_TYPES
        ):
            raise ValueError(f"PoC 6 {phase} optimiser counters disagree with cycles")
        if completed and (cycles != limit or any(metrics[f"{phase}_{kind}_steps"] != cycles for kind in WALKER_SAC_STEP_TYPES)):
            raise ValueError(f"PoC 6 completed {phase} budget disagrees with counters")
    schedule = walker_hybrid_checkpoints(settings)
    if [(row["role"], row["step"]) for row in checkpoints] != schedule[:len(checkpoints)]:
        raise ValueError("PoC 6 checkpoint order is inconsistent")
    for index, row in enumerate(checkpoints):
        lengths, returns = row["lengths"], row["returns"]
        count = len(settings["eval_seeds"])
        done = row["status"] == "completed"
        if (row["step"] > steps or len(lengths) != len(returns) or len(lengths) > count
                or any(type(n) is not int or n <= 0 for n in lengths) or not all(math.isfinite(r) for r in returns)
                or sum(lengths) > row["transitions"] or (done and (len(lengths) != count or sum(lengths) != row["transitions"]))
                or (not done and (row["status"] != "incomplete" or index != len(checkpoints) - 1 or completed))
                or not math.isfinite(row["seconds"]) or row["seconds"] < 0):
            raise ValueError("Invalid PoC 6 evaluation evidence")
    times = [metrics[key] for key in ("offline_training_seconds", "online_training_seconds",
                                     "checkpoint_load_seconds", "evaluation_seconds") if metrics[key] is not None]
    if (any(not math.isfinite(t) or t < 0 for t in times) or (completed and sum(times) > elapsed + 1e-9)
            or (restored and metrics["offline_training_seconds"] is not None)):
        raise ValueError("Invalid PoC 6 timing evidence")
    for part in (offline, online):
        if "state_sha256" in part and not is_sha256(part["state_sha256"]):
            raise ValueError("Malformed PoC 6 learning-state fingerprint")
    if not completed:
        return
    if not all(is_sha256(part.get("state_sha256")) for part in (offline, online)):
        raise ValueError("Missing PoC 6 learning-state fingerprint")
    measured = record["training_timing_mode"] == "cpu_wall"
    if (steps != settings["steps"] or len(checkpoints) != len(schedule) or "resident_offline" not in online
            or (metrics["online_training_seconds"] is not None) != measured
            or (metrics["offline_training_seconds"] is not None) != (measured and not restored)
            or (metrics["checkpoint_load_seconds"] is not None) != restored
            or evidence["dataset"]["transition_count"] != 50000):
        raise ValueError("Incomplete PoC 6 training or evaluation evidence")
    root = 100 + record["run_index"]
    if offline["training_seed"] != root or offline["seeds"] != {
        name: derive_seed(root, WALKER_PRETRAIN_SCHEMA, name) % (2**63) for name in ("replay", "sac_update")
    }:
        raise ValueError("PoC 6 offline seeds disagree with PoC 5")
    for name, seed, fresh in (("actor", 44, True), ("critics", 45, True), ("targets", 45, None)):
        fingerprint = offline["fingerprints"][name]
        if (fingerprint["status"] != "PASSED" or fingerprint["initialisation_seed"] != seed
                or not is_sha256(fingerprint["initial_sha256"])
                or fingerprint["initial_sha256"] != fingerprint["reference_sha256"]
                or fingerprint["optimizer_fresh"] is not fresh):
            raise ValueError(f"Invalid PoC 6 initialisation evidence: {name}")
    boundary = offline["boundary"]
    if restored:
        source = offline["source_checkpoint"]
        if (any(boundary[key] != source[key] for key in ("schema", "cycles", "alpha", "model_sha256"))
                or offline["state_sha256"] != offline["source_state_sha256"]):
            raise ValueError("PoC 6 restored boundary disagrees with PoC 5 source")
    state = read_walker_boundary(boundary, settings["offline_updates"], folder, record["run_index"])
    if walker_learning_fingerprint(state) != offline["state_sha256"]:
        raise ValueError("PoC 6 pretraining state fingerprint mismatch")
    return state


def walker_summary_rows(records, requested_runs, poc=4):
    pairs = {}
    for record in records:
        if record["status"] == "completed" and record["export_status"] == "saved":
            pairs.setdefault(record["run_index"], set()).add(record["approach"])
    complete_pairs = sum(arms == set(WALKER_APPROACHES) for arms in pairs.values())
    rows = []
    for approach in (WALKER_BATCH_APPROACHES[poc]):
        attempts = [r for r in records if r["approach"] == approach]
        completed = [r for r in attempts if r["status"] == "completed" and r["export_status"] == "saved"]
        row = {"schema": WALKER_SCHEMAS[poc],
               "poc": poc, "approach": approach, "requested_runs": requested_runs,
               "attempts": len(attempts), "saved": sum(r["export_status"] == "saved" for r in attempts),
               "completed": len(completed), "completion_rate": len(completed) / requested_runs}
        if poc == 4:
            row.update(complete_pairs=complete_pairs, incomplete_pairs=requested_runs - complete_pairs)
        for outcome in ("failed", "timeout", "interrupted"):
            row[outcome] = sum(r["status"] == outcome for r in attempts)
        if poc in (4, 6):
            row["meaningful_nominal"] = sum(r["recovery"]["meaningful_nominal"] is True for r in completed)
            for outcome in ("recovered", "not_recovered_within_budget", "not_observably_degraded"):
                row[outcome] = sum(r["recovery"]["status"] == outcome for r in completed)
        for key in {4: WALKER_METRICS, 5: WALKER_OFFLINE_METRICS, 6: WALKER_HYBRID_METRICS}[poc]:
            values = [r["metrics"][key] for r in completed if r["metrics"][key] is not None]
            row[f"{key}_mean"] = mean(values) if values else None
            row[f"{key}_std"] = stdev(values) if len(values) > 1 else None
        rows.append(row)
    return rows


def verify_walker_batch(folder, rows):
    metadata = json.loads((folder / "batch.json").read_text(encoding="utf-8"))
    settings = metadata["configuration"]
    poc = metadata["poc"]
    schema = WALKER_SCHEMAS[poc]
    if (metadata["schema"] != schema or metadata["protocol_version"] != schema
            or metadata["environment_id"] != "BipedalWalker-v3" or metadata["hardcore"] is not False):
        raise ValueError(f"Invalid PoC {poc} batch protocol")
    records = []
    pairs = {}
    pretraining = []
    provenance = None
    for path in sorted(folder.glob("run_*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if (record["batch_id"] != metadata["batch_id"] or record["export_status"] != "saved"
                or record["protocol_version"] != schema
                or record["configuration"] != settings or not 1 <= record["run_index"] <= metadata["requested_runs"]):
            raise ValueError(f"PoC {poc} record is outside the batch")
        if poc == 4:
            validate_walker_record(record)
        else:
            if poc == 5:
                state = validate_walker_offline_record(record, folder)
            else:
                state = validate_walker_hybrid_record(record, folder)
            if record["status"] == "completed":
                if provenance is None:
                    dataset_path = Path(settings["dataset_path"])
                    encoded = dataset_path.read_bytes()
                    dataset_manifest, _ = read_walker_dataset(encoded)
                    provenance = walker_dataset_provenance(dataset_path, encoded, dataset_manifest)
                if record["walker"]["dataset"] != provenance:
                    raise ValueError(f"PoC {poc} dataset provenance mismatch")
                pretraining.append((record, walker_learning_fingerprint(state),
                                    {name: value["param_groups"] for name, value in state.items()
                                     if name.endswith("_optimizer")}))
        arms = pairs.setdefault(record["run_index"], {})
        if record["approach"] in arms:
            raise ValueError(f"Duplicate PoC {poc} run")
        arms[record["approach"]] = record
        records.append(record)
    for arms in pairs.values():
        if all(name in arms and arms[name]["status"] == "completed" for name in WALKER_APPROACHES):
            validate_walker_pair(*(arms[name] for name in WALKER_APPROACHES))
    rebuilt = walker_summary_rows(records, metadata["requested_runs"], poc)
    if len(rows) != len(rebuilt):
        raise ValueError(f"PoC {poc} CSV approach count mismatch")
    for actual, expected in zip(rows, rebuilt):
        # A previous export failure can leave attempted counts above recoverable
        # JSON evidence. Completed-run statistics still use only saved records.
        unsaved = int(actual["attempts"]) - expected["saved"]
        if not 0 <= unsaved <= metadata["requested_runs"] - expected["saved"]:
            raise ValueError(f"PoC {poc} CSV unsaved count mismatch")
        for key, value in expected.items():
            if actual[key] == ("" if value is None else str(value)):
                continue
            if key in ("attempts", "failed", "timeout", "interrupted") and value <= int(actual[key]) <= value + unsaved:
                continue
            raise ValueError(f"PoC {poc} CSV disagrees with saved runs: {key}")
    print(f"{folder}: PASSED (PoC {poc} saved evidence and aggregates)")
    return poc, pretraining


def compare_walker_pretraining(offline, hybrid):
    """Compare verified checkpoint contents for corresponding offline stages."""
    left, left_hash, left_groups = offline
    right, right_hash, right_groups = hybrid
    a, b = left["walker"], right["walker"]
    if (left["run_index"] != right["run_index"]
            or left["execution_environment"] != right["execution_environment"]
            or any(left["configuration"][key] != right["configuration"][key] for key in WALKER_OFFLINE_KEYS)
            or any(a["dataset"][key] != b["dataset"][key] for key in ("file_sha256", "content_sha256"))):
        return "UNVERIFIED"
    matched = (a["training_seed"] == b["offline"]["training_seed"] and a["seeds"] == b["offline"]["seeds"]
               and a["fingerprints"] == b["offline"]["fingerprints"]
               and left_hash == right_hash and left_groups == right_groups)
    return "PASSED" if matched else "FAILED"


def run_walker_batch(project_dir, metadata, settings, *, poc=4, batch_started=None):
    schema = WALKER_SCHEMAS[poc]
    if poc == 4:
        validate_walker_settings(settings)
    folder = project_dir / "results" / "bipedalwalker" / f"poc{poc}" / metadata["batch_id"]
    if batch_started is None:
        batch_started = perf_counter()
    records = []
    code = 0
    interrupted = False
    try:
        folder.mkdir(parents=True, exist_ok=False)
    except OSError as error:
        print(f"PoC {poc} batch could not start: {error}", file=sys.stderr)
        return 1

    for index in range(1, metadata["requested_runs"] + 1):
        for approach in (WALKER_BATCH_APPROACHES[poc]):
            execution = AttemptExecution(metadata["timeout_seconds"],
                                         training_timing_mode=metadata["training_timing_mode"])
            record = {**metadata, "schema": schema, "poc": poc, "run_index": index, "approach": approach,
                      "configuration": settings, "walker": {}, "status": "failed",
                      "started_at_utc": datetime.now(timezone.utc).isoformat()}
            try:
                if poc == 4:
                    run_poc4_bipedalwalker(settings, change_aware=approach == "change_aware",
                                           run_index=index, execution=execution, evidence=record["walker"])
                else:
                    runner = run_poc5_bipedalwalker if poc == 5 else run_poc6_bipedalwalker
                    runner(settings, run_index=index, execution=execution, evidence=record["walker"],
                           checkpoint_path=folder / f"pretraining_{index:03d}.pt")
                # Check the deadline using the same observation the validators see.
                # A boundary overrun is a timeout, not a validation failure.
                execution.start_phase("pre_export_validation")
                record["attempt_execution"] = execution.observation()
                execution.check(record["attempt_execution"]["elapsed_seconds"])
                record["status"] = "completed"
                if poc == 4:
                    record["recovery"] = walker_outcome(record["walker"]["checkpoints"], settings, True)
                    record["metrics"] = walker_metrics(record)
                    validate_walker_record(record)
                elif poc == 5:
                    record["metrics"] = walker_offline_metrics(record)
                    validate_walker_offline_record(record, folder)
                else:
                    set_walker_hybrid_metrics(record)
                    validate_walker_hybrid_record(record, folder)
                json.dumps(record, allow_nan=False)
                if approach == "change_aware" and records[-1]["status"] == "completed":
                    validate_walker_pair(records[-1], record)
                execution.finish()
            except AttemptTimeout as error:
                record.update(status="timeout", error=str(error))
            except KeyboardInterrupt:
                record.update(status="interrupted", error="Ctrl+C")
                interrupted = True
            except Exception as error:
                record.update(status="failed", error=f"{type(error).__name__}: {error}")

            record["attempt_execution"] = execution.observation()
            record["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
            if poc == 4:
                record["recovery"] = walker_outcome(record["walker"].get("checkpoints", []), settings,
                                                    record["status"] == "completed")
                record["metrics"] = walker_metrics(record)
            elif poc == 5:
                record["metrics"] = walker_offline_metrics(record)
            else:
                set_walker_hybrid_metrics(record)
            record["export_status"] = "saved"
            try:
                # Preserve diagnostic evidence as strings if an invalid numeric value occurred.
                cleaned = json.loads(json.dumps(record), parse_constant=str)
                publish_result_file(folder / f"run_{index:03d}_{approach}.json",
                                    json.dumps(cleaned, indent=2, allow_nan=False) + "\n")
            except KeyboardInterrupt:
                record["export_status"] = "interrupted"
                interrupted = True
            except (OSError, ValueError, TypeError) as error:
                record["export_status"] = "failed"
                print(f"PoC {poc} export failed: {error}", file=sys.stderr)
            records.append(record)
            data = record["metrics"]
            if poc == 4:
                details = f"steps/s={data['transitions_per_second']} | {record['recovery']['status']}"
            elif poc == 5:
                details = f"cycles={data['sac_cycles']} | training seconds={data['training_seconds']}"
            else:
                details = (f"offline/online cycles={data['offline_sac_cycles']}/{data['online_sac_cycles']} | "
                           f"inherited={data['inherited_sac_cycles']} | {record['recovery']['status']}")
            print(f"PoC {poc} run {index} {approach}: {record['status']} | "
                  f"nominal={data['nominal_mean']} final shifted={data['final_shifted_mean']} | {details}")
            print_attempt_duration(record["status"], record["attempt_execution"])
            if record.get("error"):
                print(record["error"], file=sys.stderr)
            if record["status"] != "completed" or record["export_status"] != "saved":
                code = 1
            if interrupted:
                break
        if interrupted:
            break

    manifest = {**metadata, "schema": schema, "poc": poc, "configuration": settings,
                "batch_wall_seconds": perf_counter() - batch_started}
    try:
        publish_result_file(folder / "batch.json", json.dumps(manifest, indent=2) + "\n")
        rows = walker_summary_rows(records, metadata["requested_runs"], poc)
        output = StringIO(newline="")
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        publish_result_file(folder / "summary.csv", output.getvalue())
    except KeyboardInterrupt:
        interrupted = True
    except OSError as error:
        print(f"PoC {poc} summary export failed: {error}", file=sys.stderr)
        code = 1
    print(f"Results: {folder}")
    print(f"Experiment summary | batch wall time: {manifest['batch_wall_seconds']:.3f} s")
    return 130 if interrupted else code


def verify_saved_results(batch_dirs):
    """Check saved batch evidence and compatible cross-run comparisons without rewriting results."""
    records = []
    walker_pretraining = {5: [], 6: []}
    supplied_walker_pocs = set()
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
            if not rows:
                raise ValueError("CSV has no summary rows")
            if rows[0].get("schema") in WALKER_SCHEMAS.values():
                poc, pretraining = verify_walker_batch(folder, rows)
                if poc in walker_pretraining:
                    supplied_walker_pocs.add(poc)
                    walker_pretraining[poc].extend(pretraining)
                continue
            protocol = rows[0].get("protocol_version")
            schema = rows[0].get("measurement_schema_version")
            timing_schema = rows[0].get("timing_schema_version")
            timing_mode = rows[0].get("training_timing_mode")
            if (timing_schema not in (None, TIMING_SCHEMA)
                    or (timing_schema == TIMING_SCHEMA and schema != MEASUREMENT_SCHEMA)
                    or (timing_schema is None and timing_mode is not None)
                    or (timing_schema == TIMING_SCHEMA and timing_mode not in (
                        "cpu_wall", "off", "cuda_unavailable"
                    ))
                    or any((row.get("timing_schema_version"), row.get("training_timing_mode")) !=
                           (timing_schema, timing_mode) for row in rows)):
                raise ValueError("Unsupported or mixed training timing schema or mode")
            if timing_schema is None:
                if any(f"{metric}_samples" in rows[0] for metric in TIMING_COLUMNS):
                    raise ValueError("Training timing statistics have no schema")
                print(f"{folder}: Stage 3B training timing unavailable (historical export)")
            if protocol not in (None, PROTOCOL_VERSION) or any(
                row.get("protocol_version") != protocol for row in rows
            ):
                raise ValueError("Unsupported or mixed CSV protocol")
            if schema not in (None, MEASUREMENT_SCHEMA) or any(
                row.get("measurement_schema_version") != schema for row in rows
            ) or (schema and protocol is None):
                raise ValueError("Unsupported or mixed CSV measurement schema")
            # Phase 1 has no seed protocol field; Phase 1 and Phase 2 lack
            # Stage 3A episode lengths and schedule evidence.
            if schema is None:
                if any(f"{metric}_mean" in rows[0] for metric in MEASUREMENT_COLUMNS):
                    raise ValueError("Stage 3A CSV measurements have no schema")
                print(f"{folder}: Stage 3A measurements unavailable (historical export)")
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
                        or batch_metadata.get("protocol_version") != protocol
                        or batch_metadata.get("measurement_schema_version") != schema
                        or batch_metadata.get("timing_schema_version") != timing_schema
                        or batch_metadata.get("training_timing_mode") != timing_mode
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
                    if (record.get("protocol_version") != protocol or record["export_status"] != "saved"
                            or record["batch_id"] != rows[0]["batch_id"]
                            or record["poc"] != int(rows[0]["poc"])
                            or record["requested_runs"] != int(rows[0]["planned_runs"])
                            or not 1 <= record["run_index"] <= record["requested_runs"]
                            or record["approach"] not in POC_APPROACHES[record["poc"]]):
                        raise ValueError("Record does not belong to this batch or protocol")
                    if (record.get("timing_schema_version"), record.get("training_timing_mode")) != (
                        timing_schema, timing_mode
                    ):
                        raise ValueError("Training timing mode or schema differs from batch")
                    if timing_schema is None and "training_timing" in record:
                        raise ValueError("Training timing evidence has no schema")
                    if record.get("measurement_schema_version") != schema:
                        raise ValueError("Record measurement schema differs from batch")
                    if schema is None and "measurements" in record:
                        raise ValueError("Stage 3A JSON measurements have no schema")
                    if batch_environment is None:
                        batch_environment = record.get("execution_environment")
                    if (record.get("execution_environment") != batch_environment
                            or configurations.setdefault(record["approach"], record["configuration"])
                            != record["configuration"]):
                        raise ValueError("Incompatible execution environment or configuration in batch")
                    if record.get("timeout_seconds") != allowance:
                        raise ValueError("Record timeout allowance differs from CSV")
                    # Earlier Phase 2 records were unlimited and have no timing block.
                    timing = record.get("attempt_execution")
                    if timing is None and (schema or allowance is not None or record["status"] == "timeout"):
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
                    if schema == MEASUREMENT_SCHEMA:
                        validate_measurements(record, timing["progress_by_phase"],
                                              completed=record["status"] == "completed")
                    if timing_schema == TIMING_SCHEMA:
                        validate_training_timing(
                            record, timing["progress_by_phase"], completed=record["status"] == "completed",
                            attempt_elapsed=timing["elapsed_seconds"],
                        )
                    validate_poc1_adaptation(
                        record, timing["progress_by_phase"] if timing else {},
                        completed=record["status"] == "completed",
                    )
                    if record["status"] != "completed":
                        if record["status"] not in ("failed", "interrupted", "timeout"):
                            raise ValueError("Unknown attempt status")
                        for verification in ("individual_verification", "cross_run_verification"):
                            if record.get(verification, {}).get("status") == "FAILED":
                                print(f"{path.name}: FAILED ({record[verification]['reason']})", file=sys.stderr)
                                failed = True
                        print(f"{path.name}: NOT_APPLICABLE (attempt {record['status']} excluded from statistics)")
                        continue
                    if protocol is None:
                        validate_reward_metrics(record)
                        continue
                    validate_completed_run(record)
                    if schema is None and timing and "progress_by_phase" in timing:
                        historical = timing["progress_by_phase"]
                        total = sum(counts["optimizer_updates"].get("dqn", 0) for counts in historical.values())
                        if total != record["metrics"]["policy_updates"]:
                            raise ValueError("Historical DQN phase counts disagree with the update summary")
                        for phase, reward_key in (
                            ("online_training", "training_rewards"), ("nominal_evaluation", "stable_rewards"),
                            ("shifted_evaluation", "shifted_rewards"),
                        ):
                            if reward_key in record["metrics"] and historical.get(phase, {}).get(
                                "episode_rewards"
                            ) != record["metrics"][reward_key]:
                                raise ValueError(f"Historical {phase} returns disagree with the summary")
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
                if schema == MEASUREMENT_SCHEMA:
                    # Recalculate each CSV summary from the reconciled JSON evidence.
                    for metric in MEASUREMENT_COLUMNS:
                        samples = [r["measurements"][metric] for r in usable
                                   if r["measurements"][metric] is not None]
                        for suffix, expected in (
                            ("mean", float(np.mean(samples)) if samples else None),
                            ("std", float(np.std(samples, ddof=1)) if len(samples) > 1 else None),
                        ):
                            actual = row[f"{metric}_{suffix}"]
                            if (expected is None and actual != "") or (
                                expected is not None and (not actual or not math.isclose(
                                    float(actual), expected, rel_tol=1e-12, abs_tol=1e-12
                                ))
                            ):
                                raise ValueError(f"CSV {row['approach']} {metric}_{suffix} differs from JSON")
                if timing_schema == TIMING_SCHEMA:
                    # Recalculate from validated individual timing evidence, never
                    # from the CSV's aggregate values.
                    for metric in TIMING_COLUMNS:
                        values = [r["training_timing_metrics"][metric] for r in usable
                                  if r["training_timing_metrics"][metric] is not None]
                        if int(row[f"{metric}_samples"]) != len(values):
                            raise ValueError(f"CSV {metric} timing sample count differs from JSON")
                        for suffix, expected_value in (
                            ("mean", float(np.mean(values)) if values else None),
                            ("std", float(np.std(values, ddof=1)) if len(values) > 1 else None),
                        ):
                            actual = row[f"{metric}_{suffix}"]
                            if (expected_value is None and actual != "") or (
                                expected_value is not None and (not actual or not math.isclose(
                                    float(actual), expected_value, rel_tol=1e-12, abs_tol=1e-12
                                ))
                            ):
                                raise ValueError(f"CSV {metric}_{suffix} differs from timing evidence")
                for outcome in ("recovered", "not_recovered_within_budget", "not_observably_degraded"):
                    if outcome in row and int(row[outcome]) != sum(
                        r.get("recovery", {}).get("status") == outcome for r in usable
                    ):
                        raise ValueError(f"CSV {outcome} count differs from checkpoint evidence")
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
            if timing_schema == TIMING_SCHEMA and rows[0]["poc"] == "1":
                expected_pairs = paired_timing_rows([r for r in batch_records if r["status"] == "completed"])
                with (folder / "timing_pairs.csv").open(encoding="utf-8", newline="") as source:
                    reader = csv.DictReader(source)
                    pairs = list(reader)
                expected_cells = [
                    {key: "" if value is None else str(value) for key, value in row.items()}
                    for row in expected_pairs
                ]
                if reader.fieldnames != list(PAIR_COLUMNS) or pairs != expected_cells:
                    raise ValueError("Saved paired reductions differ from compatible attempt evidence")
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
    if supplied_walker_pocs == {5, 6}:
        paired = set()
        for i, offline in enumerate(walker_pretraining[5]):
            for j, hybrid in enumerate(walker_pretraining[6]):
                status = compare_walker_pretraining(offline, hybrid)
                if status == "UNVERIFIED":
                    continue
                left, right = offline[0], hybrid[0]
                print(f"Walker run {left['run_index']} PoC 5 / PoC 6 pretraining: {status} "
                      f"({left['batch_id']} / {right['batch_id']})")
                failed |= status == "FAILED"
                paired.update(((5, i), (6, j)))
        for poc, entries in walker_pretraining.items():
            for index, (record, _, _) in enumerate(entries):
                if (poc, index) not in paired:
                    print(f"Walker PoC {poc} {record['batch_id']} run {record['run_index']} pretraining: "
                          "UNVERIFIED (no compatible completed counterpart)")
                    unverified = True
        if not any(walker_pretraining.values()):
            print("Walker PoC 5 / PoC 6 pretraining: UNVERIFIED (no completed attempts supplied)")
            unverified = True
    elif supplied_walker_pocs:
        print("Walker cross-run pretraining comparison requires both PoC 5 and PoC 6 batches.")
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

    if args.collect_walker_dataset is not None or args.verify_walker_dataset is not None:
        path = args.verify_walker_dataset or walker_dataset_path(project_dir, args.collect_walker_dataset)
        try:
            if args.verify_walker_dataset is None:
                collect_walker_dataset(path, args.collect_walker_dataset, args.timeout)
            encoded = path.read_bytes()
            manifest, _ = read_walker_dataset(encoded)
            print(f"{path}: VERIFIED | transitions={manifest['mixture']} | "
                  f"file SHA-256={hashlib.sha256(encoded).hexdigest()}")
            return 0
        except KeyboardInterrupt:
            return 130
        except (OSError, ValueError, ImportError, AttemptTimeout, BadZipFile, EOFError, KeyError, TypeError) as error:
            print(f"Walker dataset operation unsuccessful: {error}", file=sys.stderr)
            return 1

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

    training_timing_mode = "off" if args.training_timing == "off" else (
        "cpu_wall" if device.type == "cpu" else "cuda_unavailable"
    )
    metadata = {
        "batch_id": batch_id,
        "timing_schema_version": TIMING_SCHEMA,
        "training_timing_mode": training_timing_mode,
        "batch_started_at_utc": started_at.isoformat(),
        "requested_runs": args.runs,
        "timeout_seconds": args.timeout,
        "repetition_note": REPETITION_NOTE,
        "protocol_version": PROTOCOL_VERSION,
        "measurement_schema_version": MEASUREMENT_SCHEMA,
        "execution_environment": execution_environment(),
        "git": git,
    }
    if args.poc in WALKER_SCHEMAS:
        walker_metadata = {
            key: value for key, value in metadata.items()
            if key not in ("measurement_schema_version", "timing_schema_version", "repetition_note")
        }
        schema = WALKER_SCHEMAS[args.poc]
        walker_metadata.update(protocol_version=schema, environment_id="BipedalWalker-v3", hardcore=False)
        settings = args.walker_settings
        if args.poc in (5, 6):
            settings = {key: WALKER_DEFAULTS[key] for key in WALKER_OFFLINE_KEYS if key != "offline_updates"}
            settings.update(offline_updates=args.offline_updates or 10000,
                            dataset_path=str((args.walker_dataset or walker_dataset_path(project_dir)).resolve()))
        if args.poc == 6:
            settings.update({key: args.walker_settings[key] for key in ("steps", "shift_step", "eval_interval")})
            settings["pretraining_batch"] = str(args.pretraining_batch.resolve()) if args.pretraining_batch else None
            settings["replay_capacity"] = WALKER_HYBRID_CAPACITY
            settings["meaningful_return"] = WALKER_DEFAULTS["meaningful_return"]
        return run_walker_batch(project_dir, walker_metadata, settings, poc=args.poc, batch_started=batch_started)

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
                settings = POC_SETTINGS[poc]
                if args.transition_protocol:
                    settings = {**settings, **POC1_TRANSITION_SETTINGS}
                run_poc_trial(poc, settings, run_index, batch_dir, metadata, records, previous_records)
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
